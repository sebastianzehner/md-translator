#!/usr/bin/env python3
"""
Markdown Translator - AI-powered translation tool for Markdown files
Uses Tencent Hunyuan-MT-7B for high-quality translations while preserving formatting
"""

__version__ = "1.2.3"
__author__ = "Sebastian Zehner"
__license__ = "MIT"

import os
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class MarkdownSegment:
    """Represents a Markdown segment"""

    type: str  # 'frontmatter', 'header', 'text', 'code', 'list', 'link', etc.
    content: str
    translate: bool
    original_format: str = ""


class AdvancedMarkdownTranslator:
    def __init__(
        self,
        model_name="tencent/Hunyuan-MT-7B",
        verbose=True,
        config_file="md-translator.config.yml",
    ):
        if verbose:
            print(f"Loading translation model: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,  # Use float16 to fit in GPU memory
            device_map="auto",
            trust_remote_code=True,
        )

        if verbose:
            print(f"✓ Model loaded successfully")
            # Show device placement
            if hasattr(self.model, "hf_device_map"):
                devices = set(self.model.hf_device_map.values())
                if len(devices) == 1 and "cpu" not in str(devices):
                    print(f"✓ Model fully loaded on GPU\n")
                else:
                    print(f"⚠ Model distributed across: {devices}\n")

        # Load configuration
        self.config = self._load_config(config_file)
        if verbose and self.config.get("url_rewriting", {}).get("enabled", False):
            print(f"✓ URL rewriting enabled\n")

        # Fields in front matter that should be translated
        # Supports both simple fields and nested fields (e.g., "cover.alt")
        self.translatable_frontmatter_fields = [
            "title",
            "description",
            "excerpt",
            "summary",
            "alt",  # For cover.alt
            "caption",  # For cover.caption
        ]

    def _load_config(self, config_file: str) -> dict:
        """Loads configuration from YAML file"""
        if not os.path.exists(config_file):
            # Return default config if file doesn't exist
            return {"url_rewriting": {"enabled": False, "patterns": {}}}

        try:
            with open(config_file, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
                return config if config else {}
        except Exception as e:
            print(f"Warning: Could not load config file '{config_file}': {e}")
            return {"url_rewriting": {"enabled": False, "patterns": {}}}

    def _rewrite_url(self, url: str, source_lang: str, target_lang: str) -> str:
        """Rewrites internal URLs based on language configuration"""
        # Check if URL rewriting is enabled
        url_config = self.config.get("url_rewriting", {})
        if not url_config.get("enabled", False):
            return url

        # Only rewrite internal links (starting with /)
        if not url.startswith("/"):
            return url

        # Don't rewrite if it's likely an image (has image extension)
        image_extensions = (
            ".jpg",
            ".jpeg",
            ".png",
            ".gif",
            ".svg",
            ".webp",
            ".bmp",
            ".ico",
        )
        if any(url.lower().endswith(ext) for ext in image_extensions):
            return url

        patterns = url_config.get("patterns", {})
        source_prefix = patterns.get(source_lang, "")
        target_prefix = patterns.get(target_lang, "")

        # If source prefix exists and URL starts with it, remove it
        if source_prefix and url.startswith(source_prefix):
            url = url[len(source_prefix) :]
            # Ensure URL still starts with /
            if not url.startswith("/"):
                url = "/" + url

        # Add target prefix
        if target_prefix:
            url = target_prefix + url

        return url

    def _preserve_punctuation(self, original_value: str, translated_value: str) -> str:
        """Preserves punctuation pattern from original to translated value"""
        # Common sentence-ending punctuation
        punctuation = ".!?:;,"

        # Check if original ends with punctuation
        original_has_punctuation = original_value and original_value[-1] in punctuation

        # If original has NO punctuation, remove any from translation
        if not original_has_punctuation:
            translated_value = translated_value.rstrip(punctuation)

        return translated_value

    def parse_frontmatter(
        self, frontmatter: str, source_lang="de", target_lang="en"
    ) -> str:
        """Translates only specific fields in front matter"""
        lines = frontmatter.split("\n")
        result_lines = []
        found_closing_dashes = False

        for line in lines:
            if line.strip() == "---":
                # Add translation metadata before closing ---
                if found_closing_dashes:
                    # This is the closing ---, add metadata before it
                    current_date = datetime.now().strftime("%Y-%m-%d")
                    current_time = datetime.now().strftime("%H:%M:%S")

                    # Add empty line for spacing
                    result_lines.append("")
                    # Add structured translation metadata
                    result_lines.append("translation:")
                    result_lines.append("  tool: md-translator")
                    result_lines.append(f"  version: {__version__}")
                    result_lines.append(f"  from: {source_lang}")
                    result_lines.append(f"  to: {target_lang}")
                    result_lines.append(f"  date: {current_date}")
                    result_lines.append(f'  time: "{current_time}"')
                result_lines.append(line)
                found_closing_dashes = True
                continue

            if ":" in line:
                # Preserve indentation
                indent_count = len(line) - len(line.lstrip())
                indentation = line[:indent_count]

                # Find first colon
                split_pos = line.index(":")
                key = line[:split_pos].strip()
                value = line[split_pos + 1 :].strip()

                if key in self.translatable_frontmatter_fields and value:
                    # Remove quotes if present
                    if (value.startswith('"') and value.endswith('"')) or (
                        value.startswith("'") and value.endswith("'")
                    ):
                        quote_char = value[0]
                        clean_value = value[1:-1]
                        translated_value = self.translate_text(
                            clean_value, source_lang, target_lang
                        )
                        # Preserve punctuation pattern from original
                        translated_value = self._preserve_punctuation(
                            clean_value, translated_value
                        )
                        result_lines.append(
                            f"{indentation}{key}: {quote_char}{translated_value}{quote_char}"
                        )
                    else:
                        translated_value = self.translate_text(
                            value, source_lang, target_lang
                        )
                        # Preserve punctuation pattern from original
                        translated_value = self._preserve_punctuation(
                            value, translated_value
                        )

                        # If translated value contains colon, wrap in quotes for YAML safety
                        if ":" in translated_value:
                            result_lines.append(
                                f'{indentation}{key}: "{translated_value}"'
                            )
                        else:
                            result_lines.append(
                                f"{indentation}{key}: {translated_value}"
                            )
                else:
                    # Keep line unchanged
                    result_lines.append(line)
            else:
                result_lines.append(line)

        return "\n".join(result_lines)

    def parse_markdown(self, content: str) -> List[MarkdownSegment]:
        """Parses Markdown into segments"""
        segments = []
        lines = content.split("\n")
        i = 0

        # Front Matter
        if i < len(lines) and lines[i].strip() == "---":
            i += 1
            frontmatter_lines = ["---"]
            while i < len(lines) and lines[i].strip() != "---":
                frontmatter_lines.append(lines[i])
                i += 1
            if i < len(lines):
                frontmatter_lines.append("---")
                i += 1  # Skip closing ---

            segments.append(
                MarkdownSegment(
                    type="frontmatter",
                    content="\n".join(frontmatter_lines),
                    translate=True,  # We translate selectively
                )
            )

        # Rest of document
        in_code_block = False
        code_block_lines = []
        current_paragraph = []

        while i < len(lines):
            line = lines[i]

            # Code blocks
            if line.strip().startswith("```"):
                if in_code_block:
                    # Code block end
                    code_block_lines.append(line)
                    segments.append(
                        MarkdownSegment(
                            type="code_block",
                            content="\n".join(code_block_lines),
                            translate=False,
                        )
                    )
                    code_block_lines = []
                    in_code_block = False
                else:
                    # Code block start
                    if current_paragraph:
                        segments.extend(
                            self._parse_paragraph("\n".join(current_paragraph))
                        )
                        current_paragraph = []
                    code_block_lines = [line]
                    in_code_block = True
                i += 1
                continue

            if in_code_block:
                code_block_lines.append(line)
                i += 1
                continue

            # Headers
            if re.match(r"^#{1,6}\s", line):
                if current_paragraph:
                    segments.extend(self._parse_paragraph("\n".join(current_paragraph)))
                    current_paragraph = []

                match = re.match(r"^(#{1,6}\s+)(.+)$", line)
                if match:
                    segments.append(
                        MarkdownSegment(
                            type="header",
                            content=match.group(2),
                            translate=True,
                            original_format=match.group(1),
                        )
                    )
                i += 1
                continue

            # Lists (unordered)
            if re.match(r"^[\s]*[-*+]\s", line):
                if current_paragraph:
                    segments.extend(self._parse_paragraph("\n".join(current_paragraph)))
                    current_paragraph = []

                match = re.match(r"^([\s]*[-*+]\s+)(.+)$", line)
                if match:
                    segments.append(
                        MarkdownSegment(
                            type="list_item",
                            content=match.group(2),
                            translate=True,
                            original_format=match.group(1),
                        )
                    )
                i += 1
                continue

            # Lists (ordered)
            if re.match(r"^[\s]*\d+\.\s", line):
                if current_paragraph:
                    segments.extend(self._parse_paragraph("\n".join(current_paragraph)))
                    current_paragraph = []

                match = re.match(r"^([\s]*\d+\.\s+)(.+)$", line)
                if match:
                    segments.append(
                        MarkdownSegment(
                            type="list_item",
                            content=match.group(2),
                            translate=True,
                            original_format=match.group(1),
                        )
                    )
                i += 1
                continue

            # Tables (Markdown tables with |)
            if "|" in line and not in_code_block:
                if current_paragraph:
                    segments.extend(self._parse_paragraph("\n".join(current_paragraph)))
                    current_paragraph = []

                # Collect all consecutive table lines
                table_lines = [line]
                i += 1
                while i < len(lines) and "|" in lines[i]:
                    table_lines.append(lines[i])
                    i += 1

                # Process table
                segments.append(
                    MarkdownSegment(
                        type="table",
                        content="\n".join(table_lines),
                        translate=True,
                    )
                )
                continue

            # Blockquotes
            if line.strip().startswith(">"):
                if current_paragraph:
                    segments.extend(self._parse_paragraph("\n".join(current_paragraph)))
                    current_paragraph = []

                match = re.match(r"^(>\s*)(.*)$", line)
                if match:
                    segments.append(
                        MarkdownSegment(
                            type="blockquote",
                            content=match.group(2),
                            translate=True,
                            original_format=match.group(1),
                        )
                    )
                i += 1
                continue

            # Horizontal lines
            if re.match(r"^[\s]*[-*_]{3,}[\s]*$", line):
                if current_paragraph:
                    segments.extend(self._parse_paragraph("\n".join(current_paragraph)))
                    current_paragraph = []
                segments.append(
                    MarkdownSegment(type="hr", content=line, translate=False)
                )
                i += 1
                continue

            # Empty lines
            if not line.strip():
                if current_paragraph:
                    segments.extend(self._parse_paragraph("\n".join(current_paragraph)))
                    current_paragraph = []
                segments.append(
                    MarkdownSegment(type="empty_line", content="", translate=False)
                )
                i += 1
                continue

            # Collect normal text lines
            current_paragraph.append(line)
            i += 1

        # Remaining paragraph lines
        if current_paragraph:
            segments.extend(self._parse_paragraph("\n".join(current_paragraph)))

        return segments

    def _parse_paragraph(self, text: str) -> List[MarkdownSegment]:
        """Parses a paragraph"""
        return [MarkdownSegment(type="paragraph", content=text, translate=True)]

    def _translate_table(
        self, table_content: str, source_lang: str, target_lang: str
    ) -> str:
        """Translates a Markdown table while preserving structure"""
        lines = table_content.split("\n")
        translated_lines = []

        for idx, line in enumerate(lines):
            # Split by pipes
            cells = line.split("|")

            # Check if this is a separator line (contains only -, |, :, and spaces)
            if idx == 1 and re.match(r"^[\s|:\-]+$", line):
                # This is the table separator - keep as is
                translated_lines.append(line)
                continue

            # Translate each cell
            translated_cells = []
            for cell in cells:
                cell_content = cell.strip()
                if cell_content:
                    # Cell has content - translate it
                    protected_text, protected_elements = self.protect_inline_elements(
                        cell_content
                    )
                    translated = self.translate_text(
                        protected_text, source_lang, target_lang
                    )
                    translated = self.fix_markdown_syntax(
                        translated, protected_elements
                    )
                    translated = self.restore_inline_elements(
                        translated, protected_elements, source_lang, target_lang
                    )
                    translated = self.fix_image_syntax(translated)
                    translated_cells.append(f" {translated} ")
                else:
                    # Empty cell - preserve original spacing
                    # This handles both truly empty cells and cells with only whitespace
                    translated_cells.append(cell)

            # Reconstruct the line
            translated_line = "|".join(translated_cells)
            translated_lines.append(translated_line)

        return "\n".join(translated_lines)

    def protect_inline_elements(self, text: str) -> Tuple[str, Dict[str, str]]:
        """Protects inline Markdown elements from translation"""
        protected = {}
        counter = [0]

        # Inline Code `code`
        def replace_inline_code(match):
            placeholder = f"__INLINECODE{counter[0]}__"
            protected[placeholder] = match.group(0)
            counter[0] += 1
            return placeholder

        text = re.sub(r"`[^`]+`", replace_inline_code, text)

        # Images ![alt](url) - protect URL, translate alt-text (must come BEFORE links!)
        def replace_image(match):
            alt_text = match.group(1)
            url = match.group(2)
            url_placeholder = f"__IMGURL{counter[0]}__"
            protected[url_placeholder] = url
            counter[0] += 1
            return f"![{alt_text}]({url_placeholder})"

        text = re.sub(r"!\[([^\]]*)\]\(([^\)]+)\)", replace_image, text)

        # Links [text](url) - protect completely, store for later translation
        def replace_link(match):
            link_text = match.group(1)
            url = match.group(2)
            link_placeholder = f"__LINK{counter[0]}__"
            # Store both the link text and URL for later translation
            protected[link_placeholder] = {
                "type": "link",
                "text": link_text,
                "url": url,
            }
            counter[0] += 1
            return link_placeholder

        text = re.sub(r"\[([^\]]+)\]\(([^\)]+)\)", replace_link, text)

        # Protect HTML tags completely
        def replace_html(match):
            placeholder = f"__HTML{counter[0]}__"
            protected[placeholder] = match.group(0)
            counter[0] += 1
            return placeholder

        text = re.sub(r"<[^>]+>", replace_html, text)

        # Footnote References [^1]
        def replace_footnote(match):
            placeholder = f"__FOOTNOTE{counter[0]}__"
            protected[placeholder] = match.group(0)
            counter[0] += 1
            return placeholder

        text = re.sub(r"\[\^[^\]]+\]", replace_footnote, text)

        return text, protected

    def restore_inline_elements(
        self,
        text: str,
        protected: Dict[str, str],
        source_lang: str = "de",
        target_lang: str = "en",
    ) -> str:
        """Restores protected inline elements, translating link texts"""
        # Direct replacement - handle links specially
        for placeholder, original in protected.items():
            # Check if this is a link object (dict with 'type': 'link')
            if isinstance(original, dict) and original.get("type") == "link":
                # Translate the link text
                link_text = original["text"]
                translated_text = self.translate_text(
                    link_text, source_lang, target_lang
                )
                # Rewrite URL if configured
                url = self._rewrite_url(original["url"], source_lang, target_lang)
                # Reconstruct the link
                restored_link = f"[{translated_text}]({url})"
                text = text.replace(placeholder, restored_link)
            else:
                # Normal string replacement
                text = text.replace(placeholder, original)

        # Robust restoration with regex (in case placeholders were slightly modified)
        # Search for remaining placeholders and replace them
        for placeholder_type in [
            "__IMGURL",
            "__LINK",
            "__INLINECODE",
            "__HTML",
            "__FOOTNOTE",
        ]:
            pattern = re.escape(placeholder_type) + r"\d+__"
            remaining = re.findall(pattern, text)
            for found in remaining:
                if found in protected:
                    original = protected[found]
                    if isinstance(original, dict) and original.get("type") == "link":
                        link_text = original["text"]
                        translated_text = self.translate_text(
                            link_text, source_lang, target_lang
                        )
                        # Rewrite URL if configured
                        url = self._rewrite_url(
                            original["url"], source_lang, target_lang
                        )
                        restored_link = f"[{translated_text}]({url})"
                        text = text.replace(found, restored_link)
                    else:
                        text = text.replace(found, original)

        return text

    def fix_markdown_syntax(self, text: str, protected: Dict[str, str] = None) -> str:
        """Fixes common Markdown syntax issues after translation"""
        # 1. Remove spaces between ] and ( in links/images
        text = re.sub(r"\]\s+\(", "](", text)

        # 2. Add missing ! before [...](__IMGURL...__)
        text = re.sub(r"(?<!\!)\[([^\]]+)\]\((__IMGURL\d+__)\)", r"![\1](\2)", text)

        # 3. Ensure placeholders are correctly formatted
        # In case the LLM inserted spaces into placeholders
        text = re.sub(r"__\s*([A-Z]+)\s*(\d+)\s*__", r"__\1\2__", text)

        return text

    def fix_image_syntax(self, text: str) -> str:
        """Adds missing ! before image links (after placeholder restoration)"""
        # Find all [alt](url) patterns that point to image files
        # Common image extensions: .jpg, .jpeg, .png, .gif, .svg, .webp
        pattern = r"(?<!\!)\[([^\]]+)\]\(([^\)]+\.(?:jpg|jpeg|png|gif|svg|webp|JPG|JPEG|PNG|GIF|SVG|WEBP))\)"
        text = re.sub(pattern, r"![\1](\2)", text)
        return text

    def translate_text(self, text: str, source_lang="de", target_lang="en") -> str:
        """Translates plain text"""
        if not text.strip():
            return text

        # Language mapping for prompt
        lang_map = {
            "en": "English",
            "de": "German",
            "es": "Spanish",
            "fr": "French",
            "zh": "Chinese",
            "ja": "Japanese",
            "ko": "Korean",
        }
        target_language = lang_map.get(target_lang, target_lang)

        # Create chat messages
        messages = [
            {
                "role": "user",
                "content": f"Translate the following segment into {target_language}, without additional explanation.\n\n{text}",
            }
        ]

        # Apply chat template
        tokenized_chat = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, return_tensors="pt"
        )

        # Generate translation
        outputs = self.model.generate(
            tokenized_chat.to(self.model.device),
            max_new_tokens=2048,
            top_k=20,
            top_p=0.6,
            repetition_penalty=1.05,
            temperature=0.7,
        )

        # Decode only the generated tokens (excluding input)
        input_length = tokenized_chat.shape[1]
        generated_ids = outputs[0][input_length:]
        translation = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        return translation.strip()

    def translate_segment(
        self, segment: MarkdownSegment, source_lang="de", target_lang="en"
    ) -> str:
        """Translates a single segment"""
        if segment.type == "frontmatter":
            return self.parse_frontmatter(segment.content, source_lang, target_lang)

        if segment.type == "empty_line":
            return ""

        if segment.type == "table":
            return self._translate_table(segment.content, source_lang, target_lang)

        if not segment.translate:
            return segment.content

        # Protect inline elements
        protected_text, protected_elements = self.protect_inline_elements(
            segment.content
        )

        # Translate
        translated = self.translate_text(protected_text, source_lang, target_lang)

        # Fix Markdown syntax issues (BEFORE restoration)
        translated = self.fix_markdown_syntax(translated, protected_elements)

        # Restore inline elements
        translated = self.restore_inline_elements(
            translated, protected_elements, source_lang, target_lang
        )

        # Fix image syntax (AFTER restoration)
        translated = self.fix_image_syntax(translated)

        # Add original formatting
        if segment.original_format:
            translated = segment.original_format + translated

        return translated

    def translate_markdown_file(
        self, input_file: str, output_file: str, source_lang="de", target_lang="en"
    ):
        """Translates a Markdown file"""
        print(f"\n{'='*60}")
        print(f"Translating: {input_file}")
        print(f"Output: {output_file}")
        print(f"Language: {source_lang} → {target_lang}")
        print(f"{'='*60}\n")

        # Read file
        with open(input_file, "r", encoding="utf-8") as f:
            content = f.read()

        # Parse into segments
        segments = self.parse_markdown(content)

        print(f"Found segments: {len(segments)}")

        # Translate segments
        translated_segments = []
        for i, segment in enumerate(segments):
            print(
                f"[{i+1}/{len(segments)}] {segment.type:15} | translate={segment.translate}"
            )
            translated = self.translate_segment(segment, source_lang, target_lang)
            translated_segments.append(translated)

        # Combine
        result = "\n".join(translated_segments)

        # Write file
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(result)

        print(f"\n✓ Translation saved: {output_file}\n")


# CLI
if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Translate Markdown files with AI-based translation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s blogpost.de.md -l en
  %(prog)s blogpost.de.md -l es
  %(prog)s blogpost.de.md -l en es

The source language is automatically detected from the filename (.de.md, .en.md, .es.md).
Output files are automatically named (e.g. blogpost.de.md → blogpost.en.md).
        """,
    )

    parser.add_argument("input_file", help="Input Markdown file (e.g. blogpost.de.md)")

    parser.add_argument(
        "-l",
        "--lang",
        nargs="+",
        required=True,
        metavar="LANG",
        help="Target language(s) for translation (e.g. en, es, fr). Multiple allowed.",
    )

    args = parser.parse_args()

    # Extract source language from filename
    import re

    match = re.search(r"\.([a-z]{2})\.md$", args.input_file)
    if not match:
        print(
            f"Error: Filename '{args.input_file}' must follow the format '*.XX.md' (e.g. blogpost.de.md)",
            file=sys.stderr,
        )
        sys.exit(1)

    source_lang = match.group(1)
    print(f"Detected source language: {source_lang}")

    # Check if input file exists
    import os

    if not os.path.exists(args.input_file):
        print(f"Error: File '{args.input_file}' not found", file=sys.stderr)
        sys.exit(1)

    # Initialize translator
    translator = AdvancedMarkdownTranslator()

    # Translate to all target languages
    for target_lang in args.lang:
        # Generate output filename
        output_file = re.sub(
            r"\.([a-z]{2})\.md$", f".{target_lang}.md", args.input_file
        )

        if output_file == args.input_file:
            print(
                f"Warning: Skipping {target_lang} (same as source language)",
                file=sys.stderr,
            )
            continue

        # Translate
        translator.translate_markdown_file(
            args.input_file,
            output_file,
            source_lang=source_lang,
            target_lang=target_lang,
        )

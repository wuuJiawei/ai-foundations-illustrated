"""检查教材结构。仅在审阅过正文代码后使用 --run-examples。"""
import argparse
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
FENCE = chr(96) * 3
LINK = re.compile(r"!?\[[^\]\n]*\]\(([^)\n]+)\)")
UNIT = re.compile(r'^## (\d{2}\.\d+)\s+', re.M)


def check(condition, where, message):
    if not condition:
        raise ValueError(f"{where}　{message}")


def blocks(text, language):
    pattern = rf"^{FENCE}{language}\n(.*?)\n{FENCE}$"
    return re.findall(pattern, text, re.M | re.S)


def local_links(path, text):
    count = 0
    for address in LINK.findall(text):
        ref = urlsplit(address)
        if ref.scheme in ("http", "https"):
            continue
        target = (path.parent / unquote(ref.path)).resolve() if ref.path else path
        check(target.is_relative_to(ROOT) and target.is_file(), path.name, address)
        if ref.fragment:
            anchors = re.findall(r'<a (?:id|name)="([^"]+)"', target.read_text(encoding="utf-8"))
            check(unquote(ref.fragment) in anchors, path.name, f"无对应锚点 {address}")
        count += 1
    return count


def example(section, number, run):
    code, outputs = blocks(section, "python"), blocks(section, "text")
    check(len(code) == len(outputs) == 1, number, "需要一段代码与一份预期输出")
    compile(code[0], number, "exec")
    if run:
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", "-c", code[0]],
                cwd=tmp, capture_output=True, encoding="utf-8", timeout=10,
            )
        check(result.returncode == 0, number, result.stderr)
        check(result.stdout.rstrip() == outputs[0].rstrip(), number,
              f"输出 {result.stdout!r} 与预期 {outputs[0]!r} 不符")


def chapter(path, text, run):
    locations = list(UNIT.finditer(text))
    check(locations, path.name, "没有编号小节")
    check("![" in text[:locations[0].start()], path.name, "导读缺图")
    check("## 延伸阅读" in text and "https://" in text.split("## 延伸阅读")[-1],
          path.name, "缺少延伸阅读")
    for i, match in enumerate(locations, 1):
        number = match[1]
        check(number == f"{path.stem}.{i}", number, "小节编号不连续")
        check(text.count(f'<a name="s{path.stem}-{i}">') == 1, number, "缺少唯一的章节锚点")
        section = text[match.start():].split("\n## ", 1)[0]
        check(f"](../figures/{number}.svg)" in section and "![" in section,
              number, "缺少独立配图")
        check(re.search(r'^### .+？', section, re.M), number, "缺少导入问题")
        check("计算推导" in section or "判定规则" in section, number, "缺少推导或规则")
        check("**应用与边界**" in section and "**知识关联**" in section,
              number, "缺少应用、边界或关联")
        check(section.count("<details>") == section.count("</details>") >= 3,
              number, "折叠区不完整")
        check(re.search(r'\*\*自测\*\*.+?\n\n<details>\n<summary>.+?</summary>\n\n\S.*?\n\n</details>',
                        section), number, "缺少自测或解析")
        for expr in blocks(section, "math"):
            check(expr.count("{") == expr.count("}"), number, "数学括号不匹配")
        example(section, number, run)
    return len(locations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-examples", action="store_true", help="执行已审阅的正文 Python 示例")
    args = parser.parse_args()
    links = units = chapters = 0
    index = (ROOT / "README.md").read_text(encoding="utf-8")
    for path in sorted(ROOT.rglob("*.md")):
        if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        text = path.read_text(encoding="utf-8")
        links += local_links(path, text)
        if path.parent == ROOT / "chapters" and path.stem.isdigit():
            chapters += 1
            check(f"(chapters/{path.name})" in index, path.name, "首页没有章节链接")
            units += chapter(path, text, args.run_examples)
    figures = list((ROOT / "figures").glob("*.svg"))
    check(chapters and units and figures, "教材", "章节或配图为空")
    for path in figures:
        svg = ET.parse(path).getroot()
        check(svg.tag.endswith("}svg") and svg.find("{*}title") is not None,
              path.name, "SVG 缺少标题或命名空间")
    action = "已逐节执行并核对输出" if args.run_examples else "仅检查示例语法"
    print(f"{chapters} 章，{units} 节，{len(figures)} 张图，{links} 个本地链接。{action}。")


if __name__ == "__main__":
    main()

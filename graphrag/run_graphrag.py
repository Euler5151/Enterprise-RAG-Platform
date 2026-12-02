"""GraphRAG 一键运行脚本（通义千问）

用法:
    python run_graphrag.py                              直接运行，依次执行下方演示问题
    python run_graphrag.py --index                      重新构建索引后再执行演示问题
    python run_graphrag.py "客户经理被投诉一次扣多少分？"     只提问指定问题
    python run_graphrag.py --method global "问题"        指定检索方法提问

检索方法: basic / local / global / drift
"""

import os
import subprocess
import sys
from pathlib import Path

# 目录约定
BASE_DIR = Path(__file__).resolve().parent
GRAPHRAG_DIR = BASE_DIR / "graphrag"
VENV_PYTHON = GRAPHRAG_DIR / ".venv" / "Scripts" / "python.exe"
PROJECT_ROOT = BASE_DIR / "graphrag_demo"

METHODS = ("basic", "local", "global", "drift")

# 演示问题：直接运行脚本时按顺序执行
DEMO_QUERIES = [
    ("basic", "客户经理被投诉一次扣多少分？"),
    ("local", "客户经理评聘申报时间是怎样规定的？"),
    ("global", "客户经理的考核标准包括哪些内容？"),
]


def parse_args(argv):
    """解析命令行参数，返回 (是否建索引, 检索方法, 问题文本)"""
    method = "basic"
    do_index = False
    words = []

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--index":
            do_index = True
        elif arg == "--method":
            i += 1
            if i >= len(argv):
                raise SystemExit("--method 需要一个取值，例如 --method global")
            method = argv[i]
        elif arg in ("-h", "--help"):
            print(__doc__)
            raise SystemExit(0)
        else:
            words.append(arg)
        i += 1

    if method not in METHODS:
        raise SystemExit(f"不支持的检索方法: {method}，可选: {', '.join(METHODS)}")

    return do_index, method, " ".join(words).strip()


def run_graphrag(args):
    """调用虚拟环境中的 graphrag 命令"""
    cmd = [str(VENV_PYTHON), "-m", "graphrag", *args, "--root", str(PROJECT_ROOT)]
    print(f"\n> {' '.join(cmd)}\n", flush=True)

    # 统一使用 UTF-8 输出，并让 litellm 使用本地模型价格表，避免访问外网
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

    subprocess.run(cmd, cwd=str(GRAPHRAG_DIR), env=env, check=True)


def check_env():
    """检查运行所需的环境"""
    if not VENV_PYTHON.exists():
        raise SystemExit(f"未找到虚拟环境解释器: {VENV_PYTHON}")
    if not PROJECT_ROOT.exists():
        raise SystemExit(f"未找到 GraphRAG 项目目录: {PROJECT_ROOT}")
    if not os.getenv("DASHSCOPE_API_KEY"):
        raise SystemExit("请先设置环境变量 DASHSCOPE_API_KEY")


def main():
    check_env()
    do_index, method, question = parse_args(sys.argv[1:])

    if do_index:
        run_graphrag(["index"])

    if question:
        run_graphrag(["query", "--method", method, question])
        return

    # 未指定问题时，依次执行演示问题
    for order, (demo_method, demo_question) in enumerate(DEMO_QUERIES, start=1):
        print("\n" + "=" * 70)
        print(f"[{order}/{len(DEMO_QUERIES)}] 检索方式: {demo_method}")
        print(f"问题: {demo_question}")
        print("=" * 70, flush=True)
        run_graphrag(["query", "--method", demo_method, demo_question])


if __name__ == "__main__":
    main()

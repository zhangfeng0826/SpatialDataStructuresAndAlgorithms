"""
批量运行《空间数据结构与算法》配套代码，汇总每个脚本的运行结果
对应教材各章程序清单（程序 X-Y）与附录 E 的 16 组上机实验

说明：
1. 逐章递归遍历 Chapter1~Chapter10 下的全部 .py 并按文件名排序，用当前解释器
   （sys.executable）在“脚本所在目录”启动子进程。工作目录必须切到脚本目录：仓库里大量
   脚本靠同目录模块导入（如 Chapter6 的 point.py、kdtree.py）和写死相对路径的
   demo_dem.tif 工作，换工作目录就会 ImportError 或读不到文件。
2. 子进程强制 MPLBACKEND=Agg 与 PYTHONIOENCODING=utf-8：前者让 plt.show() 空转而不弹窗，
   后者保证中文摘要与中文报错不乱码；stdin 接 DEVNULL，防止个别脚本的 input() 卡住。
   单脚本有独立超时（默认 180 s），超时即杀进程并判为 TIMEOUT，完整输出写入系统临时目录
   （<TEMP>/sdsa_run_logs/<章节>/<脚本>.log），控制台每个脚本只留一行结论。
3. 结果分四类：PASS（退出码 0）、FAIL（退出码非 0）、SKIP（stderr 出现 ModuleNotFoundError /
   ImportError，或脚本自述缺依赖后正常退出，如未装 whitebox）、TIMEOUT。结尾按章打印汇总表
   与失败清单；只要出现 FAIL 或 TIMEOUT，进程退出码即为 1，便于课前自检与 CI 直接判断。

用法：
    python run_all.py                  # 跑全部章节
    python run_all.py --list           # 只列不跑
    python run_all.py --chapter 4      # 只跑第 4 章
    python run_all.py --only kdtree    # 只跑文件名含 kdtree 的脚本
    python run_all.py --timeout 60     # 单脚本超时改为 60 s

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
import unicodedata

# 章节名按数字顺序显式列出：字符串排序会把 Chapter10 排到 Chapter2 前面
CHAPTER_NAMES = ["Chapter{}".format(i) for i in range(1, 11)]

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"
TIMEOUT = "TIMEOUT"
STATUSES = (PASS, FAIL, SKIP, TIMEOUT)

# 脚本自述“缺依赖”的中文措辞（如 whitebox 未安装时打印提示后 sys.exit(0)）
_MISSING_DEP_MARKERS = ("未安装", "缺少依赖", "请先安装", "未找到依赖")


def repo_root():
    """仓库根目录即本文件所在目录"""
    return os.path.dirname(os.path.abspath(__file__))


def normalize_chapter(text):
    """
    把用户输入统一成 ChapterN 形式
    实现思路：去掉“chapter”前缀再取数字，兼容 4、chapter4、Chapter 4 三种写法。
    功能：章节参数归一化
    :param text: 命令行传入的 --chapter 值
    :return: 归一化后的章节名，无法识别时原样返回
    """
    token = str(text).strip().lower().replace("chapter", "").strip()
    if token.isdigit():
        return "Chapter{}".format(int(token))
    return str(text).strip()


def collect_scripts(root, chapters, keyword=None):
    """
    收集待运行的脚本
    实现思路：按 chapters 给定的章节顺序逐章 os.walk 递归遍历（含 Bentley-Ottmann、TIN 等
    子目录），章内按“章内相对路径”排序，使每次运行顺序固定、日志可逐条对照上一轮结果。
    功能：得到有序的待运行脚本清单
    :param root: 仓库根目录
    :param chapters: 待运行的章节名列表
    :param keyword: 文件名过滤关键字（不区分大小写），None 表示不过滤
    :return: [(章节名, 脚本绝对路径), ...]
    """
    keyword = keyword.lower() if keyword else None
    selected = []
    for chapter in chapters:
        chapter_dir = os.path.join(root, chapter)
        if not os.path.isdir(chapter_dir):
            print("提示：未找到章节目录 {}，已跳过".format(chapter))
            continue
        found = []
        for dir_path, dir_names, file_names in os.walk(chapter_dir):
            dir_names.sort()  # 让子目录的遍历顺序也稳定
            for name in file_names:
                if not name.lower().endswith(".py"):
                    continue
                if keyword and keyword not in name.lower():
                    continue
                full_path = os.path.join(dir_path, name)
                rel_path = os.path.relpath(full_path, chapter_dir)
                found.append((rel_path.lower(), full_path))
        found.sort(key=lambda item: item[0])
        selected.extend((chapter, path) for _, path in found)
    return selected


def classify(returncode, stdout, stderr):
    """
    按退出码与输出给一次运行定级
    实现思路：先认“缺库”的硬证据——stderr 里的 ModuleNotFoundError / ImportError 无论退出码
    是多少都算 SKIP；再按退出码判 PASS / FAIL；退出码 0 时还要看脚本是否在自述缺依赖后
    主动跳过（如第 8 章 whitebox 分支），这类也归 SKIP 而不是 PASS，避免把“没跑”当成“跑过”。
    功能：归类运行结果
    :param returncode: 子进程退出码
    :param stdout: 标准输出文本
    :param stderr: 标准错误文本
    :return: PASS / FAIL / SKIP 之一
    """
    if "ModuleNotFoundError" in stderr or "ImportError" in stderr:
        return SKIP
    if returncode != 0:
        return FAIL
    output = stdout + stderr
    for marker in _MISSING_DEP_MARKERS:
        if marker in output:
            return SKIP
    return PASS


def error_lines(stdout, stderr, limit=3):
    """
    取错误摘要
    实现思路：优先用 stderr（异常栈都在这里），stderr 为空时退回 stdout；只留非空行，
    每行截到 160 字符，避免长路径把终端撑开。
    功能：生成失败脚本的前几行错误摘要
    :param stdout: 标准输出文本
    :param stderr: 标准错误文本
    :param limit: 最多保留的行数
    :return: 摘要行列表
    """
    source = stderr.strip() or stdout.strip()
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    return [line[:160] for line in lines[:limit]]


def write_log(root, chapter, script_path, header, stdout, stderr):
    """
    把单次运行的完整输出落盘
    实现思路：日志按 <TEMP>/sdsa_run_logs/<章节>/<脚本所在子目录>/ 保存，文件名与脚本同名
    （.py 换 .log），这样 Chapter3/Bentley-Ottmann 与 Chapter3 根目录下同名脚本的日志不会
    互相覆盖。
    功能：写出日志文件
    :param root: 仓库根目录
    :param chapter: 章节名
    :param script_path: 脚本绝对路径
    :param header: 日志首行的运行信息
    :param stdout: 标准输出文本
    :param stderr: 标准错误文本
    :return: 日志文件绝对路径
    """
    rel_path = os.path.relpath(script_path, os.path.join(root, chapter))
    log_dir = os.path.join(tempfile.gettempdir(), "sdsa_run_logs", chapter,
                           os.path.dirname(rel_path))
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, os.path.splitext(os.path.basename(script_path))[0] + ".log")
    with open(log_path, "w", encoding="utf-8", errors="replace") as fp:
        fp.write(header + "\n")
        fp.write("=" * 60 + " stdout " + "=" * 60 + "\n")
        fp.write(stdout)
        fp.write("\n" + "=" * 60 + " stderr " + "=" * 60 + "\n")
        fp.write(stderr + "\n")
    return log_path


def run_script(root, chapter, script_path, timeout):
    """
    在脚本所在目录运行单个脚本并归类
    实现思路：用 sys.executable 起子进程，cwd 设为脚本目录（相对路径与同目录导入才不会错），
    环境变量覆盖 MPLBACKEND / PYTHONIOENCODING，stdin 接 DEVNULL；输出按 UTF-8 解码后
    写日志（子进程已由 PYTHONIOENCODING 保证输出编码）。超时由 subprocess 杀进程后抛
    TimeoutExpired，此处直接判 TIMEOUT；子进程起不来（解释器缺失等）按 FAIL 处理。
    功能：运行一个脚本
    :param root: 仓库根目录
    :param chapter: 章节名
    :param script_path: 脚本绝对路径
    :param timeout: 单脚本超时秒数
    :return: (状态, 耗时秒, 错误摘要行列表, 日志路径)
    """
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"          # 无显示环境下让 plt.show() 空转，不弹窗、不阻塞
    env["PYTHONIOENCODING"] = "utf-8"  # 中文摘要在管道中不乱码
    env["PYTHONUTF8"] = "1"

    cmd = [sys.executable, os.path.basename(script_path)]
    started = time.time()
    stdout = ""
    stderr = ""
    status = FAIL

    try:
        completed = subprocess.run(
            cmd,
            cwd=os.path.dirname(script_path),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
        )
        stdout = completed.stdout.decode("utf-8", "replace")
        stderr = completed.stderr.decode("utf-8", "replace")
        status = classify(completed.returncode, stdout, stderr)
    except subprocess.TimeoutExpired as exc:
        # 超时后子进程已被杀掉，未读完的管道内容可能为空，故一律加提示行
        stdout = (exc.stdout or b"").decode("utf-8", "replace")
        stderr = (exc.stderr or b"").decode("utf-8", "replace")
        status = TIMEOUT
        stderr = "超过 {} s 未结束，已强制终止\n".format(timeout) + stderr
    except OSError as exc:
        status = FAIL
        stderr = "启动子进程失败：{}".format(exc)

    elapsed = time.time() - started
    header = "脚本：{}\n解释器：{}\n结果：{}\n耗时：{:.1f} s\n".format(
        script_path, sys.executable, status, elapsed)
    log_path = write_log(root, chapter, script_path, header, stdout, stderr)
    return status, elapsed, error_lines(stdout, stderr), log_path


def display_width(text):
    """终端显示宽度：中日韩全角字符按两格计，用于汇总表对齐"""
    width = 0
    for char in text:
        width += 2 if unicodedata.east_asian_width(char) in ("F", "W") else 1
    return width


def pad(text, width, right=False):
    """
    按显示宽度补空格
    实现思路：先算字符串的显示宽度（中文占两格），再补足差额；right=True 时右对齐，
    用于数字列。
    功能：汇总表的单元格对齐
    :param text: 单元格文本
    :param width: 目标列宽（显示宽度）
    :param right: 是否右对齐
    :return: 补齐后的字符串
    """
    text = str(text)
    filler = " " * max(width - display_width(text), 0)
    return filler + text if right else text + filler


def print_summary(results, chapters):
    """
    打印汇总表与失败清单
    实现思路：先按章累加 PASS/FAIL/SKIP/TIMEOUT 与耗时，再逐行输出；失败清单只列 FAIL 与
    TIMEOUT，并附上日志里前 3 行错误摘要。
    功能：输出结尾汇总与错误定位信息
    :param results: [(章节名, 脚本相对名, 状态, 耗时, 摘要行, 日志路径), ...]
    :param chapters: 实际运行的章节顺序
    :return: FAIL 与 TIMEOUT 的总条数
    """
    print("")
    print(pad("章节", 12) + pad("PASS", 6, True) + pad("FAIL", 6, True)
          + pad("SKIP", 6, True) + pad("TIMEOUT", 9, True) + pad("耗时(s)", 10, True))
    print("-" * (12 + 6 + 6 + 6 + 9 + 10))

    total = dict((status, 0) for status in STATUSES)
    total_elapsed = 0.0
    failures = []
    for chapter in chapters:
        rows = [item for item in results if item[0] == chapter]
        if not rows:
            continue
        counts = dict((status, 0) for status in STATUSES)
        chapter_elapsed = 0.0
        for _, rel_name, status, elapsed, summary, log_path in rows:
            counts[status] += 1
            chapter_elapsed += elapsed
            total[status] += 1
            if status in (FAIL, TIMEOUT):
                failures.append((chapter, rel_name, status, summary, log_path))
        total_elapsed += chapter_elapsed
        print(pad(chapter, 12) + pad(counts[PASS], 6, True) + pad(counts[FAIL], 6, True)
              + pad(counts[SKIP], 6, True) + pad(counts[TIMEOUT], 9, True)
              + pad("%.1f" % chapter_elapsed, 10, True))
    print("-" * (12 + 6 + 6 + 6 + 9 + 10))
    print(pad("合计", 12) + pad(total[PASS], 6, True) + pad(total[FAIL], 6, True)
          + pad(total[SKIP], 6, True) + pad(total[TIMEOUT], 9, True)
          + pad("%.1f" % total_elapsed, 10, True))
    print("共 {} 个脚本：PASS {} / FAIL {} / SKIP {} / TIMEOUT {}".format(
        len(results), total[PASS], total[FAIL], total[SKIP], total[TIMEOUT]))

    if not failures:
        print("")
        print("全部脚本运行通过（SKIP 表示当前环境缺少可选依赖，属正常）。")
        return 0

    print("")
    print("需要处理的脚本：")
    for chapter, rel_name, status, summary, log_path in failures:
        print("  [{}] {}/{}".format(status, chapter, rel_name))
        for line in summary:
            print("        " + line)
        print("        日志：" + log_path)
    return len(failures)


def main(argv=None):
    """
    命令行入口
    实现思路：解析参数 → 收集脚本 → 可选只列不跑 → 逐个运行并即时打印一行结论 → 汇总。
    功能：批量运行并汇报结果
    :param argv: 命令行参数列表，None 时取 sys.argv[1:]
    :return: 进程退出码（有 FAIL 或 TIMEOUT 时为 1）
    """
    parser = argparse.ArgumentParser(
        description="批量运行《空间数据结构与算法》配套脚本，并按章汇总结果")
    parser.add_argument("--chapter", help="只运行指定章节，如 4 或 Chapter4")
    parser.add_argument("--only", help="只运行文件名包含该关键字的脚本（不区分大小写）")
    parser.add_argument("--timeout", type=int, default=180, help="单个脚本超时秒数，默认 180")
    parser.add_argument("--list", action="store_true", help="只列出待运行的脚本，不实际运行")
    args = parser.parse_args(argv)

    if args.timeout <= 0:
        parser.error("--timeout 必须为正整数")

    root = repo_root()
    chapters = CHAPTER_NAMES
    if args.chapter:
        chapters = [normalize_chapter(args.chapter)]
        if chapters[0] not in CHAPTER_NAMES:
            parser.error("未知章节 {}，可选范围 Chapter1~Chapter10".format(args.chapter))

    scripts = collect_scripts(root, chapters, args.only)
    if not scripts:
        print("没有找到匹配的脚本，请检查 --chapter / --only 参数。")
        return 0

    print("解释器：{}".format(sys.executable))
    print("仓库根：{}".format(root))
    print("待运行脚本：{} 个".format(len(scripts)))
    print("")

    if args.list:
        current = None
        for chapter, script_path in scripts:
            if chapter != current:
                current = chapter
                print("[{}]".format(chapter))
            print("    " + os.path.relpath(script_path, root).replace("\\", "/"))
        print("")
        print("共 {} 个脚本（--list 只列出，未运行）".format(len(scripts)))
        return 0

    results = []
    for chapter, script_path in scripts:
        rel_name = os.path.relpath(script_path, os.path.join(root, chapter)).replace("\\", "/")
        status, elapsed, summary, log_path = run_script(root, chapter, script_path, args.timeout)
        results.append((chapter, rel_name, status, elapsed, summary, log_path))
        print("[{}] {}/{}  ({:.1f} s)".format(status, chapter, rel_name, elapsed))

    failed = print_summary(results, chapters)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

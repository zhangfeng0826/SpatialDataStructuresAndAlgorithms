"""
冒泡排序演示（大 O 记号入门示例）
对应教材 1.x 节：算法的输入输出与时间复杂度的直观感受

说明：
1. 读入 10 个整数做升序冒泡排序，用于观察比较与交换次数随数据规模增长的趋势，
   是讲解大 O 记号时最常用的"小而全"例子。冒泡排序时间 O(n^2)、额外空间 O(1)。
2. 输入优先从标准输入逐行读取 10 个整数；若标准输入不可用（IDE 直接运行、批量运行或
   CI 环境）、读到 EOF、或输入非法/数量不足，则自动改用内置样本并打印一行提示，
   因此本程序在任何环境下都能直接运行，不会阻塞等待键盘输入。
3. 本文件当前演示的是排序，文件名沿用旧名，后续版本将改名。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""

import sys

# 内置样本：标准输入不可用时使用（10 个整数）
SAMPLE_NUMBERS = [42, 7, 19, 88, 3, 56, 24, 71, 15, 60]

# 需要输入的整数个数
COUNT = 10


def read_numbers(count=COUNT):
    """优先从标准输入读 count 个整数，读不到或输入非法时返回内置样本"""
    # 无标准输入（如 pythonw 等无控制台环境）时 input() 不可用，直接用内置样本
    if sys.stdin is None:
        print('标准输入不可用，改用内置样本：%s' % SAMPLE_NUMBERS)
        return list(SAMPLE_NUMBERS)

    numbers = []
    try:
        for i in range(count):
            # 逐行读入，一行一个整数；非交互环境不打印提示符，避免提示符粘在错误信息上
            prompt = 'int%d: ' % i if sys.stdin.isatty() else ''
            numbers.append(int(input(prompt)))
    except (EOFError, KeyboardInterrupt, OSError, ValueError):
        # EOF 表示没有更多可读数据；ValueError 表示输入不是整数
        print('标准输入不可用或输入不合法，改用内置样本：%s' % SAMPLE_NUMBERS)
        return list(SAMPLE_NUMBERS)

    return numbers


def bubble_sort(numbers):
    """冒泡排序（升序），返回排好序的新列表，不修改传入列表"""
    result = list(numbers)
    for i in range(len(result)):
        for j in range(i + 1, len(result)):
            # 前面元素大于后面元素则交换，把较大值逐步换到后面
            if result[i] > result[j]:
                result[i], result[j] = result[j], result[i]
    return result


def main():
    # 原始输入序列
    numbers = read_numbers()
    print('排序前：', numbers)
    # 排序后的序列
    print('排序后：', bubble_sort(numbers))


if __name__ == '__main__':
    main()

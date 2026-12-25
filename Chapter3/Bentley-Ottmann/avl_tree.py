"""
Bentley–Ottmann 扫描线状态结构的 AVL 树：bintrees.AVLTree 的接口兼容替代
对应教材 3.4 节程序 3-6（line_seg_intersection.py）

说明：
1. 程序 3-6 原来用第三方库 bintrees 的 AVLTree 保存扫描线状态 T。bintrees 最后
   一个版本发布于 2020 年，之后的 Python 版本改掉了一些它依赖的老写法，在 Python
   3.12 上无论如何都装不上，于是这一整段程序会直接报
   ModuleNotFoundError: No module named 'bintrees' 而跑不起来。本文件用纯 Python
   重写一棵 AVL 树，只提供原程序真正用到的那部分接口，使程序 3-6 在没装 bintrees
   的环境里也能原样运行，无需改动算法本身。
2. 接口对齐 bintrees.AVLTree：insert / remove / discard / get / min_item /
   max_item / succ_key / prev_key / succ_item / prev_item / floor_key /
   ceiling_key / clear / is_empty，以及 __len__ / __contains__ / __getitem__ /
   __setitem__ / __delitem__ / __iter__。键的先后一律用键自身的 < 判断（只做
   key < node.key 与 node.key < key 的双向比较，不调用 >），不引入额外的比较
   函数；本程序中键是 Segment，它的 < 按点与直线的侧向关系 sideplr 定义，
   而 > 被写成了"非 <"，用 > 会把同一线段判成"大于自己"，故一律避开 >。
3. 平衡策略是 AVL：插入、删除时沿回溯路径更新高度，左右子树高度差超过 1 时用
   单旋（LL / RR）或双旋（LR / RL）恢复平衡；floor / ceiling / prev / succ 不必
   "先查再回退"，而是自根向下一次搜索并随时记录最接近的候选结点。因此插入与
   相邻查找都是 O(log n)。
4. 删除要特别注意：程序 3-6 在事件点 p 上会执行 s.lp = p、s.status = INTERIOR，
   即作为键的 Segment 会被就地修改端点，而 Segment 的 < 又是由端点算出的侧向
   关系，于是"同一个线段在修改前后与别的线段的先后关系"会变，单靠比较路径会
   既找不到结点（discard 静默失败）又重复挂接（同一线段在树中出现多份），状态
   结构 T 因此越滚越大、事件无限重生。故本实现额外用一个 id -> 结点 的索引，
   插入、删除、判存在都先按对象同一性定位结点，删除再按结点对象做一次深度优先
   的结构摘除（最坏 O(n)），保证"一条线段在树中最多一份"、"删的就是那一份"。
   这是本文件与 bintrees 唯一的实现差异，对外接口与语义不变。
5. 错误语义与 bintrees 保持一致：键不存在时 remove / __delitem__ / __getitem__
   抛 KeyError；floor_key、ceiling_key、prev_key、succ_key 在不存在合格键时抛
   KeyError（程序 3-6 正是靠捕获 KeyError 判断"已经到最左/最右端"）；min_item、
   max_item 在空树上抛 ValueError；discard 对不存在的键静默返回。

@author: zhangfeng
@license:
@contact: zhangfeng@sdau.edu.cn
"""


class _AVLNode:
    """
    AVL 树的结点

    实现思路：结点只存 key、value 与左右孩子引用，外加由孩子高度推算出的高度，
             不单独保存平衡因子，避免插入删除时两处信息不同步。
    功能：AVL 树的基本存储单元
    :param key: 键，结点在树中的位置由键之间的 < 比较决定
    :param value: 与键绑定的值，可为任意对象
    """

    __slots__ = ('key', 'value', 'left', 'right', 'height')

    def __init__(self, key, value):
        self.key = key                  # 键（本程序为线段 Segment）
        self.value = value              # 值（本程序为线段的可读字符串）
        self.left = None                # 左孩子，键更小
        self.right = None               # 右孩子，键更大
        self.height = 1                 # 以自身为根的子树高度，叶结点为 1


def _height(node):
    """
    取子树高度
    实现思路：空子树高度定为 0，与叶结点高度 1 衔接，省去到处判空。
    功能：避免对 None 反复判空
    :param node: 子树根结点，可为 None
    :return: 子树高度，空树返回 0
    """
    return node.height if node is not None else 0


def _update_height(node):
    """
    重算结点高度
    实现思路：高度 = 左右子树高度的较大值 + 1。
    功能：旋转与回溯时同步高度
    :param node: 待更新的结点
    :return: 无
    """
    node.height = 1 + max(_height(node.left), _height(node.right))


def _rotate_left(node):
    """
    左旋（RR 情况的单旋）
    实现思路：右孩子升为子树根，原根挂到它的左孩子上；原右孩子的左子树改挂到
             原根的右边，这样中序顺序不变。
    功能：把偏高的右分支压低一层
    :param node: 失衡子树的根
    :return: 旋转后该子树的新根
    """
    new_root = node.right
    node.right = new_root.left
    new_root.left = node
    _update_height(node)
    _update_height(new_root)
    return new_root


def _rotate_right(node):
    """
    右旋（LL 情况的单旋）
    实现思路：左孩子升为子树根，原根挂到它的右孩子上；原左孩子的右子树改挂到
             原根的左边，中序顺序保持不变。
    功能：把偏高的左分支压低一层
    :param node: 失衡子树的根
    :return: 旋转后该子树的新根
    """
    new_root = node.left
    node.left = new_root.right
    new_root.right = node
    _update_height(node)
    _update_height(new_root)
    return new_root


def _rebalance(node):
    """
    恢复 AVL 平衡
    实现思路：先重算高度，再比较左右子树高度差：差 2 及以上是 LL 或 LR（左重），
             差 -2 及以下是 RR 或 RL（右重）；LR 需先对左孩子左旋、再对自身右旋，
             RL 反之。
    功能：插入、删除后沿回溯路径消除失衡
    :param node: 刚更新过孩子的结点
    :return: 该子树的新根
    """
    _update_height(node)
    diff = _height(node.left) - _height(node.right)
    if diff > 1:                                        # 左重
        if _height(node.left.left) < _height(node.left.right):
            node.left = _rotate_left(node.left)         # LR：先左旋左孩子
        return _rotate_right(node)                      # 再右旋自身
    if diff < -1:                                       # 右重
        if _height(node.right.right) < _height(node.right.left):
            node.right = _rotate_right(node.right)      # RL：先右旋右孩子
        return _rotate_left(node)                       # 再左旋自身
    return node


def _cmp(key, other):
    """
    统一的键比较
    实现思路：先看 key < other，再用 == 判同一个键；若两者皆不成立（两个键比较
             不出先后，又不是同一个键），按"key 更大"处理。插入与所有查询都调用
             本函数，从而全树共用同一个全序，不会出现"插入走右、查询当成相等"
             这种自相矛盾的分流。
    功能：为插入、查找、取相邻键提供一致的三值比较
    :param key: 待比较的键
    :param other: 与之比较的另一个键
    :return: key 更小返回 -1，相等返回 0，其余返回 1
    """
    if key < other:
        return -1
    if key == other:
        return 0
    return 1


def _insert(node, key, value):
    """
    递归插入
    实现思路：用统一比较 _cmp 分流：更小走左，与 node.key 相等则覆盖值，其余
             （既不小于、也不相等）按"更大"走右。这样既不会把同一个键插入两份，
             也不会把"比较不出先后但并不是同一个键"的两个键合成一个——本程序的
             Segment 用 sideplr 定义 <，端点被就地修改后可能出现前后矛盾的比较
             结果，正是靠这一条保住每个线段各自一个结点。回溯时逐层更新高度并重平衡。
    功能：把 (key, value) 放入子树
    :param node: 当前子树根，可为 None
    :param key: 待插入的键
    :param value: 待插入的值
    :return: (新子树根, 是否新增了结点, 承载该键的结点)
    """
    if node is None:
        new_node = _AVLNode(key, value)
        return new_node, True, new_node
    c = _cmp(key, node.key)
    if c < 0:
        node.left, added, hit = _insert(node.left, key, value)
    elif c == 0:
        node.value = value                              # 同一个键，覆盖值
        return node, False, node
    else:
        node.right, added, hit = _insert(node.right, key, value)
    return _rebalance(node), added, hit


def _remove_node(node, target):
    """
    按结点对象删除
    实现思路：先做一次深度优先遍历把目标结点找出来（本程序的键会被就地修改端点，
             比较关系不可靠，只能按对象同一性识别），再做结构摘除：目标结点至多
             一个孩子时用孩子顶替，两个孩子俱全时取右子树最小结点（中序后继）的
             键值顶上来，并以指针操作把后继摘下。回溯时逐层更新高度并重平衡。
    功能：摘除指定的结点
    :param node: 当前子树根，可为 None
    :param target: 待摘除的结点对象
    :return: (新子树根, 真正离开树的结点, 接手其键值的结点)；未找到时后两项为 None
    """
    if node is None:
        return None, None, None
    if node is target:
        if node.left is None:                           # 只有右孩子或为叶
            return node.right, node, None
        if node.right is None:                          # 只有左孩子
            return node.left, node, None
        node.right, succ = _detach_min(node.right)      # 中序后继上移顶替
        node.key, node.value = succ.key, succ.value
        return _rebalance(node), succ, node
    node.left, detached, takeover = _remove_node(node.left, target)
    if detached is None:
        node.right, detached, takeover = _remove_node(node.right, target)
    return _rebalance(node), detached, takeover


def _detach_min(node):
    """
    摘下子树中的最小结点
    实现思路：一路向左递归到最小结点，把它的右孩子（最小结点没有左孩子）顶上来，
             回溯时重平衡。全程只按指针走，不再按键比较，故即使键的比较关系不是
             严格全序（如本程序按侧向关系定义的线段顺序）也不会摘错结点或把结点
             重复挂接。
    功能：为删除"有两个孩子的结点"提供中序后继
    :param node: 子树根，不可为 None
    :return: (新子树根, 被摘下的最小结点)
    """
    if node.left is None:
        return node.right, node
    node.left, detached = _detach_min(node.left)
    return _rebalance(node), detached


def _find(node, key):
    """
    按比较路径查找结点
    实现思路：每步只走一侧，分流规则与 _insert 完全一致（都用 _cmp），走到空即为
             不存在，不必递归。
    功能：定位键所在结点
    :param node: 当前子树根
    :param key: 待查找的键
    :return: 命中的结点，未找到返回 None
    """
    while node is not None:
        c = _cmp(key, node.key)
        if c < 0:
            node = node.left
        elif c == 0:
            return node
        else:
            node = node.right
    return None


def _min_node(node):
    """
    子树最小结点
    实现思路：一路向左到底。
    功能：取中序首结点
    :param node: 子树根，可为 None
    :return: 最小结点，空树返回 None
    """
    if node is None:
        return None
    while node.left is not None:
        node = node.left
    return node


def _max_node(node):
    """
    子树最大结点
    实现思路：一路向右到底。
    功能：取中序末结点
    :param node: 子树根，可为 None
    :return: 最大结点，空树返回 None
    """
    if node is None:
        return None
    while node.right is not None:
        node = node.right
    return node


class AVLTree:
    """
    平衡二叉查找树（AVL），接口与 bintrees.AVLTree 兼容

    实现思路：以 _AVLNode 组成二叉查找树，任意结点左右子树高度差不超过 1；插入、
             删除都走递归并在回溯时旋转恢复平衡；floor / ceiling / prev / succ
             用一次向下搜索并记录候选结点的方式实现。所有方法都直接使用键自身的
             < 比较，不包装比较函数；另用 id -> 结点 的索引定位结点，以便键被
             就地修改后仍能准确删除。
    功能：为 Bentley–Ottmann 扫描线提供"按当前扫描位置有序的线段集合"T，
         支持插入、删除、取相邻线段、以及按键遍历
    :param items: 初始元素，可为 None、字典、AVLTree 或可迭代对象；可迭代对象中
                  的元素若是长度为 2 的序列则视为 (键, 值)，否则键与值同为该元素
    """

    def __init__(self, items=None):
        self._root = None                               # 树根
        self._count = 0                                 # 结点数
        self._index = {}                                # id(键) -> 结点，按同一性定位
        if items is None:
            return
        if isinstance(items, AVLTree):
            for key, value in items.items():
                self.insert(key, value)
        elif isinstance(items, dict):
            for key, value in items.items():
                self.insert(key, value)
        else:
            for element in items:
                if isinstance(element, (tuple, list)) and len(element) == 2:
                    self.insert(element[0], element[1])
                else:
                    self.insert(element, element)

    def __len__(self):
        """
        结点数
        实现思路：计数器随插入、删除加减，避免每次遍历统计。
        功能：支持 len(tree)
        :return: 树中键值对的数量
        """
        return self._count

    def __bool__(self):
        """
        真值判断
        实现思路：结点数非零即为真。
        功能：支持 if tree / while tree 之类的写法
        :return: 非空返回 True
        """
        return self._count > 0

    def __contains__(self, key):
        """
        键存在性判断
        实现思路：先按对象同一性查索引，再按比较路径走一遍，能找到即存在。
        功能：支持 key in tree
        :param key: 待查找的键
        :return: 存在返回 True
        """
        return self._locate(key) is not None

    def __getitem__(self, key):
        """
        按键取值
        实现思路：先定位结点再取值，未命中即抛 KeyError。
        功能：支持 tree[key]
        :param key: 键
        :return: 与该键绑定的值
        """
        node = self._locate(key)
        if node is None:
            raise KeyError(key)
        return node.value

    def __setitem__(self, key, value):
        """
        按键赋值
        实现思路：等价于 insert，键已存在则覆盖值。
        功能：支持 tree[key] = value
        :param key: 键
        :param value: 值
        :return: 无
        """
        self.insert(key, value)

    def __delitem__(self, key):
        """
        按键删除
        实现思路：等价于 remove，键不存在时抛 KeyError。
        功能：支持 del tree[key]
        :param key: 键
        :return: 无
        """
        self.remove(key)

    def __iter__(self):
        """
        按键升序遍历
        实现思路：用显式栈模拟中序遍历（左-根-右），不递归，也不受递归深度限制，
                 同时不必一次生成整张键表。
        功能：支持 for key in tree / list(tree)
        :return: 键的迭代器
        """
        stack = []
        node = self._root
        while stack or node is not None:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            yield node.key
            node = node.right

    def __repr__(self):
        """
        可读字符串
        实现思路：按中序展开键值对拼成字典样式的字符串。
        功能：调试输出
        :return: 形如 AVLTree({...}) 的字符串
        """
        parts = ['{0!r}: {1!r}'.format(key, value)
                 for key, value in self.items()]
        return 'AVLTree({{{0}}})'.format(', '.join(parts))

    def is_empty(self):
        """
        判空
        实现思路：结点数为 0 即为空。
        功能：避免调用方自己写 len(tree) == 0
        :return: 空树返回 True
        """
        return self._count == 0

    def clear(self):
        """
        清空
        实现思路：直接丢弃根引用与索引，交给垃圾回收。
        功能：一次删除全部结点
        :return: 无
        """
        self._root = None
        self._count = 0
        self._index = {}

    def insert(self, key, value):
        """
        插入键值对
        实现思路：先查索引，同一个键对象已在树中就直接改值；否则递归下降到空位
                 新建叶结点，回溯时更新高度并按需旋转。若下降途中遇到一个"既不
                 小于也不大于"的键，视为同一个键，只覆盖它的值，结点数不变。
        功能：新增或更新一个元素
        :param key: 键
        :param value: 与键绑定的值
        :return: 无
        """
        node = self._index.get(id(key))
        if node is not None and node.key is key:
            node.value = value
            return
        self._root, added, node = _insert(self._root, key, value)
        self._index[id(key)] = node
        if added:
            self._count += 1

    def remove(self, key):
        """
        删除指定键
        实现思路：先定位结点，再按结点对象做结构摘除（至多一个孩子时由孩子顶替，
                 两个孩子俱全时用中序后继的键值顶上来），最后清理指向该结点的索引。
                 之所以不按键比较路径删，是因为本程序的键会被就地修改端点。
        功能：删除一个元素
        :param key: 待删除的键
        :return: 无
        """
        node = self._locate(key)
        if node is None:
            raise KeyError(key)
        self._root, detached, takeover = _remove_node(self._root, node)
        if detached is None:
            raise KeyError(key)
        self._count -= 1
        for k, v in list(self._index.items()):
            if v is detached:                           # 该结点已离开树
                if takeover is None:                    # 没有结点接手它的键：条目作废
                    del self._index[k]
                else:                                   # 键已被中序后继顶到别处
                    self._index[k] = takeover

    def discard(self, key):
        """
        删除指定键（键不存在时不报错）
        实现思路：捕获 remove 抛出的 KeyError 并忽略，语义与集合的 discard 相同。
        功能：供"可能已经不在树中"的删除使用，程序 3-6 的 T.discard(s) 即依赖此行为
        :param key: 待删除的键
        :return: 无
        """
        try:
            self.remove(key)
        except KeyError:
            pass

    def get(self, key, default=None):
        """
        按键取值（不存在时返回默认值）
        实现思路：定位到结点就取值，否则给默认值。
        功能：免去 try/except 的取值方式
        :param key: 键
        :param default: 键不存在时的返回值
        :return: 值与默认值之一
        """
        node = self._locate(key)
        return default if node is None else node.value

    def _locate(self, key):
        """
        按键定位结点
        实现思路：先用 id -> 结点 的索引按对象同一性命中，这一步 O(1)；索引没有
                 命中时再按比较路径自根下降。索引是必须的：程序 3-6 会修改作为键的
                 线段端点，比较关系前后不一致，只靠比较路径会查不到已在树中的键。
        功能：为查找、删除、判存在提供统一的结点定位
        :param key: 待查找的键
        :return: 命中的结点，未找到返回 None
        """
        node = self._index.get(id(key))
        if node is not None and node.key is key:
            return node
        return _find(self._root, key)

    def min_item(self):
        """
        最小元素
        实现思路：从根一路向左到底。空树无最小元素，按 bintrees 的习惯抛 ValueError。
        功能：取键最小的键值对
        :return: (键, 值)
        """
        node = _min_node(self._root)
        if node is None:
            raise ValueError('Tree is empty')
        return node.key, node.value

    def max_item(self):
        """
        最大元素
        实现思路：从根一路向右到底。空树抛 ValueError，与 bintrees 一致。
        功能：取键最大的键值对
        :return: (键, 值)
        """
        node = _max_node(self._root)
        if node is None:
            raise ValueError('Tree is empty')
        return node.key, node.value

    def _floor_node(self, key):
        """
        不大于给定键的最大键所在结点
        实现思路：自根向下，比 key 大的结点往左走，其余（等于或无法比较）先记作
                 候选再往右找更大的，与插入时的分流规则完全一致。
        功能：floor_key / floor_item 的内部实现
        :param key: 参照键
        :return: 命中的结点，不存在返回 None
        """
        node = self._root
        candidate = None
        while node is not None:
            c = _cmp(key, node.key)
            if c < 0:                                   # node.key 更大
                node = node.left
            elif c == 0:
                return node
            else:
                candidate = node
                node = node.right
        return candidate

    def _ceiling_node(self, key):
        """
        不小于给定键的最小键所在结点
        实现思路：与 _floor_node 对称，比 key 小的往右走，其余先记作候选再往左。
        功能：ceiling_key / ceiling_item 的内部实现
        :param key: 参照键
        :return: 命中的结点，不存在返回 None
        """
        node = self._root
        candidate = None
        while node is not None:
            c = _cmp(key, node.key)
            if c < 0:
                candidate = node
                node = node.left
            elif c == 0:
                return node
            else:
                node = node.right
        return candidate

    def _prev_node(self, key):
        """
        严格小于给定键的最大键所在结点
        实现思路：自根向下记录"小于 key"的候选；遇到与 key 相等的结点时答案即其
                 左子树的最右结点。
        功能：prev_key / prev_item 的内部实现
        :param key: 参照键
        :return: 命中的结点，不存在返回 None
        """
        node = self._root
        candidate = None
        while node is not None:
            c = _cmp(key, node.key)
            if c < 0:
                node = node.left
            elif c == 0:
                tail = _max_node(node.left)             # 前驱在左子树中最右处
                if tail is not None:                    # 左子树为空则用路径上的候选
                    candidate = tail
                break
            else:
                candidate = node
                node = node.right
        return candidate

    def _succ_node(self, key):
        """
        严格大于给定键的最小键所在结点
        实现思路：与 _prev_node 对称，遇到与 key 相等的结点时答案即其右子树的最左结点。
        功能：succ_key / succ_item 的内部实现
        :param key: 参照键
        :return: 命中的结点，不存在返回 None
        """
        node = self._root
        candidate = None
        while node is not None:
            c = _cmp(key, node.key)
            if c < 0:
                candidate = node
                node = node.left
            elif c == 0:
                tail = _min_node(node.right)            # 后继在右子树中最左处
                if tail is not None:                    # 右子树为空则用路径上的候选
                    candidate = tail
                break
            else:
                node = node.right
        return candidate

    def floor_key(self, key):
        """
        不大于给定键的最大键（键本身可以命中）
        功能：取"左邻/自身"，程序 3-6 的 get_lr 用它找 s 下方最近的线段
        :param key: 参照键
        :return: 满足 k <= key 的最大键
        """
        node = self._floor_node(key)
        if node is None:
            raise KeyError(key)
        return node.key

    def ceiling_key(self, key):
        """
        不小于给定键的最小键（键本身可以命中）
        功能：取"右邻/自身"，程序 3-6 的 get_lr 用它找 s 上方最近的线段
        :param key: 参照键
        :return: 满足 k >= key 的最小键
        """
        node = self._ceiling_node(key)
        if node is None:
            raise KeyError(key)
        return node.key

    def prev_key(self, key):
        """
        严格小于给定键的最大键
        功能：取前驱键，程序 3-6 用它找 sp 下方相邻线段
        :param key: 参照键
        :return: 满足 k < key 的最大键
        """
        node = self._prev_node(key)
        if node is None:
            raise KeyError(key)
        return node.key

    def succ_key(self, key):
        """
        严格大于给定键的最小键
        功能：取后继键，程序 3-6 用它找 spp 上方相邻线段
        :param key: 参照键
        :return: 满足 k > key 的最小键
        """
        node = self._succ_node(key)
        if node is None:
            raise KeyError(key)
        return node.key

    def prev_item(self, key):
        """
        前驱元素
        实现思路：与 prev_key 走同一条下降路径，只是返回结点上的键值对。
        功能：取严格小于给定键的最大键值对
        :param key: 参照键
        :return: (键, 值)
        """
        node = self._prev_node(key)
        if node is None:
            raise KeyError(key)
        return node.key, node.value

    def succ_item(self, key):
        """
        后继元素
        实现思路：与 succ_key 走同一条下降路径，只是返回结点上的键值对。
        功能：取严格大于给定键的最小键值对
        :param key: 参照键
        :return: (键, 值)
        """
        node = self._succ_node(key)
        if node is None:
            raise KeyError(key)
        return node.key, node.value

    def keys(self):
        """
        全部键
        实现思路：__iter__ 本身即按中序产出键，直接复用。
        功能：供 for / list / 推导式使用
        :return: 键的迭代器
        """
        return iter(self)

    def values(self):
        """
        全部值
        实现思路：与 items 同样是显式栈的中序遍历，只是只产出结点值，顺序与 keys 一致。
        功能：遍历值
        :return: 值的迭代器
        """
        stack = []
        node = self._root
        while stack or node is not None:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            yield node.value
            node = node.right

    def items(self):
        """
        全部键值对
        实现思路：按中序遍历，逐个产出 (键, 值)。
        功能：遍历元素，供构造拷贝与调试输出使用
        :return: (键, 值) 的迭代器
        """
        stack = []
        node = self._root
        while stack or node is not None:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            yield node.key, node.value
            node = node.right

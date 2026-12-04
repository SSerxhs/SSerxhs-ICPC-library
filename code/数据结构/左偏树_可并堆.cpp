// 固定数组池的小根左偏树，外部定义 N，编号范围 [1,N)。同值按编号取小。
// 数组约 34N 字节，N 大时实例放全局或 static，避免栈溢出。
// 一次 init 内每个编号只能 new_node 一次，删除后不能复用；update 保留编号。
// 堆以任意活节点编号引用，删除该节点后引用失效，调用者应保存操作返回的新根。
// f/sz 是独立的并查集，rt 存其堆根；tf 是树父亲，不能路径压缩。
// merge/erase/del/update 为 O(log N)，另有并查集均摊 O(alpha(N))；空间 O(N)。
struct left_tree
{
	int jl[N]{}, v[N]{}, f[N]{}, c[N][2]{}, tf[N]{}, sz[N]{}, rt[N]{}, n = 0;
	bool ed[N], used[N];
	left_tree() { init(); }
	void init(int nn = 0, const int *a = nullptr)
	{
		assert(0 <= nn && nn < N);
		n = 0;
		memset(used, 0, sizeof used);
		memset(ed, 1, sizeof ed);
		jl[0] = -1;
		v[0] = f[0] = sz[0] = rt[0] = tf[0] = c[0][0] = c[0][1] = 0;
		for (int i = 1; i <= nn; ++i) new_node(i, a ? a[i] : 0);
	}
	int new_node(int x, int value)// 按指定编号建立独立堆；init 后未用过的编号才合法
	{
		assert(0 < x && x < N && !used[x]);
		n = max(n, x); used[x] = true; ed[x] = false;
		v[x] = value; f[x] = rt[x] = x; sz[x] = 1;
		jl[x] = tf[x] = c[x][0] = c[x][1] = 0;
		return x;
	}
	bool contains(int x) const { return 0 < x && x <= n && used[x] && !ed[x]; }
	int leader(int x)// 内部并查集代表元，删除代表元不会破坏其他活节点的归属
	{
		return f[x] == x ? x : f[x] = leader(f[x]);
	}
	int getf(int x)// 任意活节点 -> 所在堆根；0、未建点、已删除均返回 0
	{
		return contains(x) ? rt[leader(x)] : 0;
	}
	int mg(int x, int y)// 内部结构合并；外部应调用 merge，以同步并查集
	{
		if (!x || !y) return x | y;
		if (v[x] > v[y] || (v[x] == v[y] && x > y)) swap(x, y);// 大根堆改比较符
		c[x][1] = mg(c[x][1], y); tf[c[x][1]] = x;
		if (jl[c[x][0]] < jl[c[x][1]]) swap(c[x][0], c[x][1]);
		jl[x] = jl[c[x][1]] + 1;
		return x;
	}
	int merge(int x, int y)// 参数为任意活节点；无效参数视为空堆，返回合并后根
	{
		x = getf(x); y = getf(y);
		if (!x || !y) return x | y;
		int a = leader(x), b = leader(y);
		if (a == b) return x;
		int z = mg(x, y); tf[z] = 0;
		if (sz[a] < sz[b]) swap(a, b);
		f[b] = a; sz[a] += sz[b]; rt[a] = z;
		return z;
	}
	int insert(int heap, int x, int value)// 建点 x 并插入 heap 所在堆，返回根
	{
		return merge(heap, new_node(x, value));
	}
	int getv(int x)// 前提：x 是活节点
	{
		int r = getf(x); assert(r);
		return v[r];
	}
	int erase(int x)// 按编号删除任意节点，返回原堆的新根；无效编号返回 0
	{
		if (!contains(x)) return 0;
		int a = leader(x), p = tf[x], z = mg(c[x][0], c[x][1]);
		if (z) tf[z] = p;
		if (!p) rt[a] = z;
		else c[p][c[p][1] == x] = z;
		ed[x] = true; jl[x] = tf[x] = c[x][0] = c[x][1] = 0;
		while (p)
		{
			if (jl[c[p][0]] < jl[c[p][1]]) swap(c[p][0], c[p][1]);
			int rank = jl[c[p][1]] + 1;
			if (jl[p] == rank) break;// 秩未变即可停止，不能沿可能很长的左链走到底
			jl[p] = rank; p = tf[p];
		}
		return rt[a];
	}
	int del(int x) { return erase(getf(x)); }// 删除 x 所在堆的堆顶，返回新根
	int del_all(int x) { return erase(x); }// 兼容旧接口，也允许 x 为根
	int update(int x, int value)// 前提：x 是活节点；改值，保留编号和所属堆，返回根
	{
		assert(contains(x));
		int a = leader(x), r = erase(x);
		ed[x] = false; v[x] = value;
		rt[a] = mg(r, x); tf[rt[a]] = 0;
		return rt[a];
	}
	void out(int nn)
	{
		for (int i = 1; i <= min(nn, n); ++i) if (used[i])
			printf("%d: c%d&%d f%d v%d deleted%d\n", i, c[i][0], c[i][1], f[i], v[i], int(ed[i]));
	}
};

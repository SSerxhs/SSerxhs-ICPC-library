
namespace chordal_graph//下标从 1 开始，无向简单图，色数等于最大团大小
{
	const int N = 2e5 + 2;//点数
	bool ed[N];
	vector<int> e[N];
	int n;
	void init(int _n, const vector<pair<int, int>> &edges)
	{
		n = _n;
		for (int i = 1; i <= n; i++) e[i].clear();
		for (auto [u, v] : edges) e[u].push_back(v), e[v].push_back(u);
	}
	vector<int> perfect_seq(int _n, const vector<pair<int, int>> &edges)//MCS
	{
		init(_n, edges);
		static int d[N];
		static vector<int> buc[N];
		int i, mx = 0;
		memset(d + 1, 0, n * sizeof d[0]);
		memset(ed + 1, 0, n * sizeof ed[0]);
		for (i = 1; i <= n; i++) buc[i].clear();
		buc[0].resize(n);
		iota(all(buc[0]), 1);
		vector<int> r(n);
		for (i = n - 1; i >= 0; i--)
		{
			int u = 0;
			while (!u)
			{
				while (buc[mx].size()) if (ed[buc[mx].back()]) buc[mx].pop_back();
				else
				{
					ed[u = buc[mx].back()] = 1;
					buc[mx].pop_back();
					goto yes;
				}
				--mx;
			}
		yes:;
			r[i] = u;
			for (int v : e[u]) if (!ed[v]) buc[++d[v]].push_back(v), mx = max(mx, d[v]);
		}
		return r;
	}

	// 若不是 PEO，返回 {u, w, v}，其中 w、v 是 u 的后继邻居且不相邻
	// 否则返回 {0, 0, 0}
	array<int, 3> peo_violation(const vector<int> &a)
	{
		static int pos[N], head[N], nxt[N], mark[N];
		memset(head + 1, 0, n * sizeof head[0]);
		memset(mark + 1, 0, n * sizeof mark[0]);
		for (int i = 0; i < n; i++) pos[a[i]] = i;
		for (int u : a)
		{
			int w = 0;
			for (int v : e[u])
				if (pos[v] > pos[u] && (!w || pos[v] < pos[w])) w = v;
			if (w)
			{
				nxt[u] = head[w];
				head[w] = u;
			}
		}
		for (int w : a) if (head[w])
		{
			for (int v : e[w]) mark[v] = w;
			for (int u = head[w]; u; u = nxt[u])
				for (int v : e[u])
					if (pos[v] > pos[w] && mark[v] != w) return {u, w, v};
		}
		return {0, 0, 0};
	}
	bool check_perfect_seq(const vector<int> &a)
	{
		return !peo_violation(a)[0];
	}
	bool check_chordal(int _n, const vector<pair<int, int>> &edges)
	{
		return check_perfect_seq(perfect_seq(_n, edges));
	}
	vector<int> find_cycle(int _n, const vector<pair<int, int>> &edges)//若不是弦图，返回一个无弦环。首尾相连，不重复首点
	{
		auto a = perfect_seq(_n, edges);
		auto [u, w, vv] = peo_violation(a);
		if (!u) return { };
		static int pre[N];
		memset(ed + 1, 0, n * sizeof ed[0]);
		memset(pre + 1, 0, n * sizeof pre[0]);
		ed[u] = 1;
		for (int v : e[u]) if (v != w && v != vv) ed[v] = 1;
		queue<int> q;
		q.push(w); pre[w] = -1;
		while (q.size())
		{
			int x = q.front(); q.pop();
			if (x == vv) break;
			for (int y : e[x]) if (!ed[y] && !pre[y]) pre[y] = x, q.push(y);
		}
		assert(pre[vv]);
		vector<int> r;
		for (int x = vv; x != -1; x = pre[x]) r.push_back(x);
		reverse(all(r));
		r.insert(r.begin(), u);
		return r;
	}
	vector<int> color(int _n, const vector<pair<int, int>> &edges)//返回长度为 _n+1。其中 0 无意义
	{
		auto a = perfect_seq(_n, edges);
		reverse(all(a));
		memset(ed + 1, 0, n * sizeof ed[0]);
		vector<int> r(_n + 1);
		for (int u : a)
		{
			for (int v : e[u]) ed[r[v]] = 1;
			int x = 1;
			while (ed[x]) ++x;
			r[u] = x;
			for (int v : e[u]) ed[r[v]] = 0;
		}
		for (int i = n + 1; i <= _n; i++) r[i] = 1;
		return r;
	}
	vector<int> max_independent(int _n, const vector<pair<int, int>> &edges)//注意有孤立点这种奇怪东西
	{
		auto a = perfect_seq(_n, edges);
		memset(ed + 1, 0, n * sizeof ed[0]);
		vector<int> r;
		for (int u : a) if (!ed[u])
		{
			r.push_back(u);
			for (int v : e[u]) ed[v] = 1;
		}
		for (int i = n + 1; i <= _n; i++) r.push_back(i);
		return r;
	}
	vector<int> max_clique(int _n, const vector<pair<int, int>> &edges)
	{
		auto a = perfect_seq(_n, edges);
		if (!n) return {1};
		static int pos[N];
		for (int i = 0; i < n; i++) pos[a[i]] = i;
		int w = 0, mx = 0;
		for (int u : a)
		{
			int cnt = 1;
			for (int v : e[u]) if (pos[v] > pos[u]) ++cnt;
			if (cnt > mx) mx = cnt, w = u;
		}
		vector<int> r = {w};
		for (int v : e[w]) if (pos[v] > pos[w]) r.push_back(v);
		return r;
	}
}
using chordal_graph::perfect_seq, chordal_graph::check_chordal, chordal_graph::find_cycle, chordal_graph::color, chordal_graph::max_independent, chordal_graph::max_clique;

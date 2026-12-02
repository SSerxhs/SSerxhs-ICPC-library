vector<int> indep_set(int n, const vector<pair<int, int>> &edges)//[0,n)
{
	vector<vector<int>> e(n);
	mt19937 rnd(998);
	vector<int> p(n), q(n), ed(n);
	iota(all(p), 0);
	shuffle(all(p), rnd);
	for (int i = 0; i < n; i++) q[p[i]] = i;
	for (auto [u, v] : edges)
	{
		e[p[u]].push_back(p[v]);
		e[p[v]].push_back(p[u]);
	}
	vector<int> r, cur;
	function<void(int)> dfs = [&](int u) {
		if (cur.size() + n - u <= r.size()) return;
		if (u == n)
		{
			r = cur;
			return;
		}
		if (!ed[u])
		{
			cur.push_back(u);
			for (int v : e[u]) ++ed[v];
			dfs(u + 1);
			for (int v : e[u]) --ed[v];
			cur.pop_back();
		}
		if (ed[u] || e[u].size()) dfs(u + 1);
	}; dfs(0);
	for (int &x : r) x = q[x];
	sort(all(r));
	return r;
}


const int N = 60;
ll e[N], mask, cnt;
int n;
void dfs(ll rest, ll cur)
{
	for (int i = 0; i < n; i++) if ((rest >> i & 1) && __builtin_popcountll(e[i] & rest) >= 3)
	{
		rest ^= 1ll << i;
		dfs(rest ^ (rest & e[i]), cur | 1ll << i);
		dfs(rest, cur);
		return;
	}
	ll way = 1;
	for (int i = 0; i < n; i++) if ((rest >> i & 1) && __builtin_popcountll(e[i] & rest) <= 1)
	{
		vector<int> c = {i};
		rest ^= 1ll << i;
		int x = i;
		while (e[x] & rest) c.push_back(x = __lg(e[x] & rest)), rest ^= 1ll << x;
		for (int j = 0; j < c.size(); j += 2) cur |= 1ll << c[j];
		if (c.size() % 2 == 0) way *= c.size() / 2 + 1;
	}
	for (int i = 0; i < n; i++) if ((rest >> i & 1) && __builtin_popcountll(e[i] & rest) == 2)
	{
		vector<int> c = {i};
		rest ^= 1ll << i;
		int x = i;
		while (e[x] & rest) c.push_back(x = __lg(e[x] & rest)), rest ^= 1ll << x;
		for (int j = 0; j + 1 < c.size(); j += 2) cur |= 1ll << c[j];
		if (c.size() % 2 == 0) way <<= 1;
		else way *= c.size();
	}
	int cc = __builtin_popcountll(cur), cm = __builtin_popcountll(mask);
	if (cc > cm) mask = cur, cnt = way;
	else if (cc == cm) cnt += way;
}
pair<vector<int>, ll> max_indep(int _n, vector<pair<int, int>> eg) // [1, n]
{
	n = _n;
	fill_n(e, n, 0);
	for (auto [u, v] : eg)
	{
		--u, --v;
		e[u] |= 1ll << v;
		e[v] |= 1ll << u;
	}
	mask = cnt = 0;
	dfs((1ll << n) - 1, 0);
	vector<int> r;
	for (int i = 0; i < n; i++) if (mask >> i & 1) r.push_back(i + 1);
	return {r, cnt};
}

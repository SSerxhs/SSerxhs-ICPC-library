// 结点从 1 开始；调用者提供 N 和无向树邻接表 e。
vector<int> e[N];
int dfn[N], dep[N], nfd[N], top[N], f[N], sz[N], hc[N], pre[N], fir[N], lst2[N];
int caterpillar_id;
void dfs1(int u)
{
    sz[u] = 1;
    for (int v : e[u]) if (v != f[u])
    {
        dep[v] = dep[u] + 1;
        f[v] = u;
        dfs1(v);
        sz[u] += sz[v];
        if (sz[v] > sz[hc[u]]) hc[u] = v;
    }
    if (f[u]) erase(e[u], f[u]);
}
void dfs2(int u)
{
    if (!dfn[u])
    {
        dfn[u] = ++caterpillar_id;
        nfd[caterpillar_id] = u;
    }
    if (top[u] == u)
    {
        vector<int> stk;
        for (int v = u; v; v = hc[v])
        {
            for (int w : e[v]) if (w != hc[v])
            {
                dfn[w] = ++caterpillar_id;
                nfd[caterpillar_id] = w;
                pre[v] = caterpillar_id;
                cmin(fir[v], caterpillar_id);
                lst2[v] = caterpillar_id;
            }
            stk.push_back(v);
        }
        for (int i = (int)stk.size() - 2; i >= 0; i--)
        {
            cmin(fir[stk[i]], fir[stk[i + 1]]);
            cmax(lst2[stk[i]], lst2[stk[i + 1]]);
        }
        for (int i = 1; i < stk.size(); i++)
        {
            cmax(pre[stk[i]], pre[stk[i - 1]]);
        }
    }
    top[hc[u]] = top[u];
    if (hc[u]) dfs2(hc[u]);
    for (int v : e[u]) if (v != hc[u]) dfs2(top[v] = v);
}
// 构造会从 e 中删掉父边；再次构造前需重新提供无向邻接表。
void build_caterpillar(int n, int root = 1)
{
    caterpillar_id = 0;
    for (int u = 0; u <= n; u++)
    {
        dfn[u] = dep[u] = nfd[u] = top[u] = f[u] = sz[u] = hc[u] = pre[u] = lst2[u] = 0;
        fir[u] = 0x3f3f3f3f;
    }
    dep[root] = 1;
    dfs1(root);
    dfs2(top[root] = root);
}
// 返回链 u..v 与其相邻结点在 dfn 序中的闭区间，空区间被删除。
vector<pair<int, int>> caterpillar_segments(int u, int v)
{
    vector<pair<int, int>> w;
    while (top[u] != top[v])
    {
        if (dep[top[u]] < dep[top[v]]) swap(u, v);
        w.push_back({fir[top[u]], pre[u]});
        if (hc[u]) w.push_back({dfn[hc[top[u]]], dfn[hc[u]]});
        else if (top[u] != u) w.push_back({dfn[hc[top[u]]], dfn[u]});
        u = f[top[u]];
    }
    if (dep[u] < dep[v]) swap(u, v);
    w.push_back({fir[v], pre[u]});
    if (hc[u]) w.push_back({dfn[hc[v]], dfn[hc[u]]});
    else if (u != v) w.push_back({dfn[hc[v]], dfn[u]});
    w.push_back({dfn[v], dfn[v]});
    if (f[v]) w.push_back({dfn[f[v]], dfn[f[v]]});
    erase_if(w, [&](const auto &x) {return x.first > x.second; });
    return w;
}

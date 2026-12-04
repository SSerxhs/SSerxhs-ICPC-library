// 改自 https://github.com/ecnerwala/cp-book/blob/master/src/tree/top_tree.hpp（CC0）
namespace top_tree
{
	template<class T = ll> struct tree//[0,n)，点权；各操作均摊O(log n)，空间O(n)
	{
		struct Q
		{
			int f = 0, c[3] = { }, sz = 0, len = 0;
			bool pat = 0, ver = 0, rev = 0;//路径簇、顶点簇、翻转；非路径边簇负责rake
			T val = 0, sum = 0, sp = 0, lz = 0, tag = 0;//点值、总和、路径和、整簇加、路径加
		};
		int n, tp;
		vector<Q> t;
		vector<int> st, bin;
		map<pair<int, int>, int> e;
		tree(const vector<T> &a) :n(a.size()), tp(n - 1), t(2 * n), st(2 * n), bin(n)
		{
			for (int i = 1; i <= n; i++)
			{
				t[i].pat = t[i].ver = 1;
				t[i].val = a[i - 1]; up(i);
			}
			for (int i = 0; i < n - 1; i++) bin[i] = n + 1 + i;
		}
	private:
		int d(int x) const
		{
			int f = t[x].f;
			return t[f].c[0] == x ? 0 : t[f].c[1] == x ? 1 : 2;
		}
		bool rt(int x) const { return !t[x].f || t[t[x].f].pat != t[x].pat; }
		void up(int x)
		{
			auto &q = t[x];
			q.sz = q.ver; q.sum = q.ver ? q.val : T(0);
			for (int y : q.c) q.sz += t[y].sz, q.sum += t[y].sum;
			q.len = q.pat ? q.ver ? 1 : t[q.c[0]].len + t[q.c[1]].len : 0;
			q.sp = q.pat ? q.ver ? q.val : t[q.c[0]].sp + t[q.c[1]].sp : T(0);
		}
		void all_add(int x, T v)
		{
			if (!x) return;
			auto &q = t[x];
			q.lz += v;
			if (q.ver) q.val += v;
			q.sum += v * q.sz; q.sp += v * q.len;
		}
		void path_add(int x, T v)
		{
			auto &q = t[x];
			q.tag += v;
			if (q.ver) q.val += v;
			q.sum += v * q.len; q.sp += v * q.len;
		}
		void flip(int x)
		{
			swap(t[x].c[0], t[x].c[1]); t[x].rev ^= 1;
		}
		void down(int x)
		{
			auto &q = t[x];
			if (q.rev)
			{
				if (!q.ver) flip(q.c[0]), flip(q.c[1]);
				q.rev = 0;
			}
			for (int y : q.c) all_add(y, q.lz);
			if (q.pat && !q.ver) path_add(q.c[0], q.tag), path_add(q.c[1], q.tag);
			q.lz = q.tag = T(0);
		}
		void down_all(int x)
		{
			int k = 0;
			for (int y = x; y; y = t[y].f) st[k++] = y;
			while (k) down(st[--k]);
		}
		int up_all(int x)
		{
			up(x);
			while (t[x].f) x = t[x].f, up(x);
			return x;
		}
		void up_par(int x)
		{
			while (t[x].f) x = t[x].f, up(x);
		}
		void rot(int x)
		{
			int f = t[x].f, g = t[f].f, k = d(x), y = t[x].c[k ^ 1];
			if (g) t[g].c[d(f)] = x;
			t[x].f = g;
			t[f].c[k] = y;
			if (y) t[y].f = f;
			t[x].c[k ^ 1] = f; t[f].f = x; up(f);
		}
		void rot2(int x, int k)
		{
			if (d(x) == k) { rot(x); return; }
			int f = t[x].f, g = t[f].f, z = t[x].c[k], y = t[z].c[k];
			if (g) t[g].c[d(f)] = x;
			t[x].f = g;
			t[f].c[k ^ 1] = y;
			if (y) t[y].f = f;
			t[z].c[k] = f; t[f].f = z; up(f);
		}
		void splay_dir(int x, int k)
		{
			while (!rt(x) && d(x) == k)
			{
				int f = t[x].f;
				if (!rt(f) && d(f) == k) rot(f);
				rot(x);
			}
		}
		void splay2(int x, int k)
		{
			while (!rt(x))
			{
				int f = t[x].f;
				if (!rt(f))
				{
					if (d(f) == d(x)) rot(f);
					else rot2(x, k);
				}
				rot2(x, k);
			}
		}
		void splay_vert(int x)
		{
			if (rt(x)) return;
			splay_dir(t[x].f, d(x));
			if (rt(t[x].f)) return;
			if (d(x) == 1) rot(t[x].f);
			int f = t[x].f;
			splay2(t[f].f, d(f));
		}
		void splay(int x)
		{
			while (!rt(x))
			{
				int f = t[x].f;
				if (!rt(f))
				{
					if (d(f) == d(x)) rot(f);
					else rot(x);
				}
				rot(x);
			}
		}
		void cut_right(int x)
		{
			splay_vert(x);
			if (rt(x) || d(x) == 1) return;
			int f = t[x].f, g = t[f].f;
			if (g) t[g].c[d(f)] = x;
			t[x].f = g;
			t[f].pat = 0; t[f].c[2] = t[f].c[1];
			for (int k = 0; k < 2; k++)
			{
				int y = t[x].c[k];
				t[f].c[k] = y;
				if (y) t[y].f = f;
			}
			t[x].c[0] = 0; t[x].c[1] = f; t[f].f = x; up(f);
		}
		int splice(int x)
		{
			splay(x); cut_right(t[x].f);
			if (!t[t[x].f].pat) rot(x);
			int f = t[x].f, g = t[f].f;
			if (g) t[g].c[d(f)] = x;
			t[x].f = g;
			for (int k = 0; k < 2; k++)
			{
				int y = t[x].c[k];
				t[f].c[k] = y;
				if (y) t[y].f = f;
			}
			t[x].c[1] = t[x].c[2]; t[x].c[0] = f;
			t[f].f = x; t[x].c[2] = 0; t[x].pat = 1; up(f);
			return f;
		}
		void splice_all(int x)
		{
			for (; x; x = t[x].f) if (!t[x].pat) splice(x);
		}
		void expose(int x)
		{
			down_all(x); splice_all(x); cut_right(x); up_all(x);
		}
		void expose_edge(int x)
		{
			down_all(x);
			int v = t[x].c[t[x].pat ? 1 : 2];
			down(v);
			while (!t[v].ver) v = t[v].c[0], down(v);
			splice_all(v); cut_right(v); up_all(v);
		}
		void meld(int x)
		{
			int v = x;
			for (;;)
			{
				down(v);
				if (t[v].ver) break;
				v = t[v].c[1];
			}
			splay_vert(v);
			if (t[v].c[0] && t[v].c[1])
			{
				int y = t[v].c[1];
				for (;;)
				{
					down(y);
					if (!t[y].c[0]) break;
					y = t[y].c[0];
				}
				splay(y); t[y].c[0] = t[v].c[0];
				t[t[y].c[0]].f = y; t[v].c[0] = 0; up(y);
			}
			else if (t[v].c[0]) t[v].c[1] = t[v].c[0], t[v].c[0] = 0;
			up_all(v);
		}
		void make_root(int x)
		{
			expose(x);
			int y = x;
			while (t[y].f) y = t[y].f;
			flip(y); meld(y); expose(x);
		}
		int path(int u, int v)
		{
			make_root(u); expose(v);
			return u == v ? v : t[v].f;
		}
		int subtree(int u, int p)
		{
			make_root(p); expose(u); return u;
		}
	public:
		bool connected(int u, int v)
		{
			make_root(++u); expose(++v);
			return u == v || t[u].f;
		}
		bool link(int u, int v)//同点或已连通返回false
		{
			if (connected(u, v)) return false;
			if (u > v) swap(u, v);
			int x = bin[--tp]; e[{u, v}] = x;
			++u; ++v; expose(u);
			while (t[u].f) u = t[u].f;
			make_root(v);
			t[x].pat = 1; t[x].c[0] = u; t[x].c[1] = v;
			t[u].f = t[v].f = x; up(x);
			return true;
		}
		bool cut(int u, int v)//不是边返回false
		{
			if (u > v) swap(u, v);
			auto it = e.find({u, v});
			if (it == e.end()) return false;
			int x = it->second;
			expose_edge(x); down(x);
			int l = t[x].c[0], r = t[x].c[1];
			t[l].f = t[r].f = 0;
			meld(l); t[x] = Q(); bin[tp++] = x; e.erase(it);
			return true;
		}
		void add_vertex(int u, T x)
		{
			expose(++u); t[u].val += x; up_all(u);
		}
		T get(int u) { expose(++u); return t[u].val; }
		void add_all(int u, T x) { make_root(++u); all_add(u, x); }
		T fold(int u) { make_root(++u); return t[u].sum; }
		int size(int u) { make_root(++u); return t[u].sz; }
		void add_subtree(int u, int p, T x)//(u,p)必须为边，修改断开该边后u一侧的所有点
		{
			u = subtree(u + 1, p + 1); all_add(u, x); up_par(u);
		}
		T fold_subtree(int u, int p) { return t[subtree(u + 1, p + 1)].sum; }
		void add_path(int u, int v, T x) { path_add(path(u + 1, v + 1), x); }//须连通，含两端
		T fold_path(int u, int v) { return t[path(u + 1, v + 1)].sp; }
	};
}

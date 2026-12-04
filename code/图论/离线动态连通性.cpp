// 原版：https://judge.yosupo.jp/submission/401546
namespace dynamic_connectivity
{
	template<class T = ll> struct amt//[0,n)，连通块加、连通块和；T支持加减及乘int
	{
		vector<int> parent, size, weight;
		vector<T> sum, lazy;
		amt(const vector<T> &a) :parent(a.size(), -1), size(a.size(), 1), weight(a.size(), INT_MAX), sum(a), lazy(a.size(), T(0)) { }
		void promote(int v)
		{
			int p = parent[v], len = size[v];
			T x = lazy[p];
			size[p] -= len;
			sum[p] -= sum[v] + x * len;
			parent[v] = parent[p];
			lazy[v] += x; sum[v] += x * len;
			if (weight[v] < weight[p])
			{
				x = lazy[v];
				lazy[p] -= x; sum[p] -= x * size[p];
				size[v] += size[p];
				sum[v] += sum[p] + x * size[p];
				swap(weight[v], weight[p]);
				parent[p] = v;
			}
		}
		void upward_maintain(int v)
		{
			while (~parent[v])
			{
				int p = parent[v];
				if (3LL * size[v] <= 2LL * size[p]) v = p;
				else promote(v);
			}
		}
		int root(int v) const
		{
			while (~parent[v]) v = parent[v];
			return v;
		}
		T potential(int v) const//祖先标记之和，不是单点权值
		{
			T x = 0;
			for (; ~v; v = parent[v]) x += lazy[v];
			return x;
		}
		pair<int, int> path_max(int u, int v)//最小瓶颈值、内部边编号；不连通{INT_MAX,-1}
		{
			//同点返回{INT_MIN,-1}；路径全为INT_MIN时编号也为-1
			upward_maintain(u); upward_maintain(v);
			int mx = INT_MIN, t = -1;
			while (u != v)
			{
				if (size[u] > size[v]) swap(u, v);
				if (!~parent[u]) return {INT_MAX, -1};
				if (weight[u] > mx) mx = weight[u], t = u;
				u = parent[u];
			}
			return {mx, t};
		}
		void cut(int v)//切内部表示树的父边；parent不是原图拓扑
		{
			int len = size[v], p = parent[v];
			T x = 0;
			for (int p = parent[v]; ~p; p = parent[p]) x += lazy[p];
			if (~p)
			{
				int ds = -len;
				T s = -(sum[v] + lazy[p] * len);
				for (;;)
				{
					size[p] += ds; sum[p] += s;
					int q = parent[p];
					if (!~q) break;
					s += lazy[q] * ds; p = q;
				}
			}
			lazy[v] += x; sum[v] += x * len;
			parent[v] = -1; weight[v] = INT_MAX;
		}
		bool add(int u, int v, int w)//加权边，INT_MIN<=w<INT_MAX；返回是否合并原先不连通的块
		{
			if (u == v) return 0;
			auto [mx, t] = path_max(u, v);
			bool merged = mx == INT_MAX;
			if (!merged)
			{
				if (w >= mx) return 0;
				cut(t);
			}
			T pu = potential(u), pv = potential(v), su = 0, sv = 0;
			int du = 0, dv = 0;
			for (;;)
			{
				if (w >= weight[u])
				{
					int p = parent[u];
					su += lazy[p] * du;
					size[p] += du; sum[p] += su;
					pu -= lazy[u]; u = p;
				}
				else if (w >= weight[v])
				{
					int p = parent[v];
					sv += lazy[p] * dv;
					size[p] += dv; sum[p] += sv;
					pv -= lazy[v]; v = p;
				}
				else
				{
					if (size[u] > size[v])
					{
						swap(u, v); swap(du, dv); swap(su, sv); swap(pu, pv);
					}
					int len = size[u], p = parent[u], ow = weight[u];
					T s = sum[u], tag = lazy[u];
					if (~p)
					{
						su += lazy[p] * du;
						du -= len; su -= s + lazy[p] * len;
						size[p] += du; sum[p] += su;
					}
					T x = pu - tag - pv;
					lazy[u] += x; sum[u] += x * len;
					T z = sum[u] + lazy[v] * len;
					dv += len; sv += z;
					size[v] += len; sum[v] += z;
					parent[u] = v; weight[u] = w; w = ow;
					if (!~p)
					{
						for (; ~parent[v]; v = parent[v])
						{
							int p = parent[v];
							sv += lazy[p] * dv;
							size[p] += dv; sum[p] += sv;
						}
						return merged;
					}
					pu -= tag; u = p;
				}
			}
		}
		bool erase(int u, int v, int w)//仅供下方离线删边：路径最大权>w时切断，不是删除原图边(u,v,w)
		{
			auto [mx, t] = path_max(u, v);
			if (!~t || w >= mx) return 0;
			cut(t); return 1;
		}
		void add_vertex(int v, T x)//单点加
		{
			upward_maintain(v);
			for (; ~v; v = parent[v]) sum[v] += x;
		}
		void add_all(int v, T x)//连通块加
		{
			upward_maintain(v);
			int r = root(v);
			lazy[r] += x; sum[r] += x * size[r];
		}
		T fold(int v)//连通块和
		{
			upward_maintain(v);
			return sum[root(v)];
		}
	};
	template<class T = ll> struct graph//先记录全部操作，再solve一次；同一无向边不能重复存在
	{
		struct Q { int u, v, w; };
		struct hash
		{
			size_t operator()(ull x) const
			{
				static const ull seed = chrono::steady_clock::now().time_since_epoch().count();
				x += seed + 0x9e3779b97f4a7c15ull;
				x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
				x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
				return x ^ (x >> 31);
			}
		};
		vector<Q> events;
		unordered_map<ull, int, hash> active;
		vector<pair<int, function<void(amt<T> &)>>> queries;
		static ull key(int u, int v)
		{
			if (u > v) swap(u, v);
			return ((ull)u << 32) | (ui)v;
		}
		void link(int u, int v)
		{
			auto [it, ok] = active.emplace(key(u, v), events.size());
			assert(ok);
			events.push_back({u, v, INT_MIN});
		}
		void cut(int u, int v)
		{
			auto it = active.find(key(u, v));
			assert(it != active.end());
			events[it->second].w = -(int)events.size();
			active.erase(it); events.push_back({u, v, 1});
		}
		template<class F> void query(F f)//回调按记录顺序执行；局部参数用值捕获
		{
			queries.emplace_back(events.size(), f);
		}
		void solve(amt<T> &tr)//tr初始只有孤立点
		{
			int k = 0;
			for (int i = 0; i < events.size(); i++)
			{
				while (k < queries.size() && queries[k].first == i) queries[k++].second(tr);
				auto [u, v, w] = events[i];
				if (w == 1) tr.erase(u, v, -(i + 1));
				else tr.add(u, v, w);
			}
			while (k < queries.size()) queries[k++].second(tr);
		}
	};
}

namespace geo
{
#define tmpl template<class T>
	using ll = long long;
	using lll = __int128;
	using db = long double;
	mt19937 rnd(chrono::steady_clock::now().time_since_epoch().count());
	tmpl using up = conditional_t<std::is_same_v<T, ll>, lll,
		conditional_t<std::is_same_v<T, db>, db, void>>;
	const db eps = 1e-7, pi = 3.1415926535897932384626434;
#define all(x) (x).begin(),(x).end()
	inline int sgn(const ll &x) { return x < 0 ? -1 : (x > 0); }
	inline int sgn(const lll &x) { return x < 0 ? -1 : (x > 0); }
	inline int sgn(const db &x)
	{
		if (abs(x) < eps) return 0;
		return x > 0 ? 1 : -1;
	}
	tmpl struct vec//* 为叉乘，dot 为点乘，只允许使用 long double 和 ll
	{
		static_assert(std::is_same_v<T, ll> || std::is_same_v<T, db>);
		mutable T x, y;
		vec() { }
		vec(T a, T b) :x(a), y(b) { }
		explicit operator vec<ll>() const { return vec<ll>(x, y); }
		operator vec<db>() const { return vec<db>(x, y); }
		vec<T> operator+(const vec<T> &o) const { return vec(x + o.x, y + o.y); }
		vec<T> operator-(const vec<T> &o) const { return vec(x - o.x, y - o.y); }
		vec<T> operator*(const T &k) const { return vec(x * k, y * k); }
		vec<T> operator/(const T &k) const { return vec(x / k, y / k); }
		T operator*(const vec<T> &o) const { return x * o.y - y * o.x; }
		T dot(const vec<T> &o) const { return x * o.x + y * o.y; }
		void operator+=(const vec<T> &o) { x += o.x; y += o.y; }
		void operator-=(const vec<T> &o) { x -= o.x; y -= o.y; }
		void operator*=(const T &k) { x *= k; y *= k; }
		void operator/=(const T &k) { x /= k; y /= k; }
		bool operator==(const vec<T> &o) const { return x == o.x && y == o.y; }
		bool operator!=(const vec<T> &o) const { return x != o.x || y != o.y; }
		db len() const { return sqrt(len2()); }//模长
		T len2() const { return x * x + y * y; }
		vec<db> rotate(db angle)
		{
			db c = cos(angle), s = sin(angle);
			return vec<db>(x * c - y * s, x * s + y * c);
		}
		vec<T> rotate_90() { return vec<T>(-y, x); }
	};
	const vec<db> npos = vec<db>(514e194, 9810e191), apos = vec<db>(145e174, 999e180), O = vec<db>(0, 0);
	tmpl int quad(const vec<T> &o)//坐标轴归右上象限，返回值 [1,4]
	{
		const static int d[4] = {1, 2, 4, 3};
		return d[(sgn(o.y) < 0) * 2 + (sgn(o.x) < 0)];
	}
	tmpl bool angle_cmp(const vec<T> &a, const vec<T> &b)
	{
		int c = quad(a), d = quad(b);
		if (c != d) return c < d;
		return a * b > 0;
	}
	tmpl db dis(const vec<T> &a, const vec<T> &b) { return (a - b).len(); }
	tmpl T dis2(const vec<T> &a, const vec<T> &b) { return (a - b).len2(); }
	tmpl vec<T> operator*(const T &k, const vec<T> &o) { return vec<T>(k * o.x, k * o.y); }
	tmpl bool operator<(const vec<T> &a, const vec<T> &b)
	{
		int s = sgn(a * b);
		return s > 0 || s == 0 && sgn(a.len2() - b.len2()) < 0;
	}
	istream &operator>>(istream &cin, vec<ll> &o) { return cin >> o.x >> o.y; }
	istream &operator>>(istream &cin, vec<db> &o)
	{
		static string s, t;
		cin >> s >> t;
		o = vec<db>(stod(s), stod(t));
		return cin;
	}
	tmpl ostream &operator<<(ostream &cout, const vec<T> &o)
	{
		if ((vec<db>)o == apos) return cout << "all position";
		if ((vec<db>)o == npos) return cout << "no position";
		return cout << '(' << o.x << ',' << o.y << ')';
	}
	tmpl struct line
	{
		vec<T> o, d;
		line() { }
		line(const vec<T> &a, const vec<T> &b);
		line(db a, db b, db c);
		bool operator!=(const line<T> &m) { return !(*this == m); }
	};
	template<> line<ll>::line(const vec<ll> &a, const vec<ll> &b) :o(a), d(b - a)
	{
		ll tmp = gcd(d.x, d.y);
		assert(tmp);
		if (d.x < 0 || d.x == 0 && d.y < 0) tmp = -tmp;
		d.x /= tmp; d.y /= tmp;
	}
	template<> line<db>::line(const vec<db> &a, const vec<db> &b) :o(a), d(b - a)
	{
		int s = sgn(d.x);
		if (s < 0 || !s && d.y < 0) d.x = -d.x, d.y = -d.y;
		assert(sgn(d.x) || sgn(d.y));
	}
	template<> line<db>::line(db a, db b, db c) : o(abs(a) > abs(b) ? vec<db>(-c / a, 0) : vec<db>(0, -c / b)), d(-b, a) { }//ax+by+c=0
	tmpl db get_angle(const vec<T> &m, const vec<T> &n) { return atan2(m * n, m.dot(n)); }
	tmpl bool operator<(const line<T> &m, const line<T> &n)
	{
		int s = sgn(m.d * n.d);
		return s ? s > 0 : m.d * m.o < n.d * n.o;
	}
	tmpl bool operator==(const line<T> &m, const line<T> &n) { return sgn(m.d * n.d) == 0 && sgn((m.o - n.o) * m.d) == 0; }
	tmpl ostream &operator<<(ostream &cout, const line<T> &o) { return cout << '(' << o.d.x << "k + " << o.o.x << " , " << o.d.y << "k + " << o.o.y << ")"; }
	tmpl vec<db> intersect(const line<T> &m, const line<T> &n)
	{
		if (!sgn(m.d * n.d)) return (!sgn(m.d * (n.o - m.o))) ? apos : npos;
		return (vec<db>)m.o + (n.o - m.o) * n.d / (db)(m.d * n.d) * (vec<db>)m.d;
	}
	tmpl db dis(const line<T> &m, const vec<T> &o) { return abs(m.d * (o - m.o) / m.d.len()); }
	tmpl db dis(const vec<T> &o, const line<T> &m) { return abs(m.d * (o - m.o) / m.d.len()); }
	tuple<vec<ll>, vec<ll>, lll, lll> proj(const line<ll> &l, const vec<ll> &p)
	{
		lll x = (lll)(p.x - l.o.x) * l.d.x + (lll)(p.y - l.o.y) * l.d.y;
		lll y = (lll)l.d.x * l.d.x + (lll)l.d.y * l.d.y;
		return {l.o, l.d, x, y};
	}
	vec<db> proj(const line<db> &l, const vec<db> &p)
	{
		return l.o + l.d * ((p - l.o).dot(l.d) / l.d.len2());
	}
	tmpl struct circle;
	template<> struct circle<db>
	{
		vec<db> o;
		db r;
		circle() { }
		circle(const vec<db> &o, const db &r = 0) :o(o), r(r) { }//圆心半径构造
		circle(const vec<db> &a, const vec<db> &b) { o = (a + b) * 0.5; r = dis(b, o); }//直径构造
		circle(const vec<db> &a, const vec<db> &b, const vec<db> &c)//三点构造外接圆（非最小圆）
		{
			auto A = (b + c) * 0.5, B = (a + c) * 0.5;
			o = intersect(line(A, A + (c - A).rotate_90()), line(B, B + (c - B).rotate_90()));
			r = dis(o, c);
		}
		circle(vector<vec<db>> a)
		{
			int n = a.size(), i, j, k;
			shuffle(all(a), rnd);
			*this = circle(a[0]);
			for (i = 1; i < n; i++) if (cover(a[i]) < 0)
			{
				*this = circle(a[i]);
				for (j = 0; j < i; j++) if (cover(a[j]) < 0)
				{
					*this = circle(a[i], a[j]);
					for (k = 0; k < j; k++) if (cover(a[k]) < 0)
						*this = circle(a[i], a[j], a[k]);
				}
			}
		}
		circle(const vector<vec<ll>> &b)
		{
			vector<vec<db>> a(b.size());
			int n = a.size(), i, j, k;
			for (i = 0; i < a.size(); i++) a[i] = b[i];
			*this = circle(a);
		}
		int cover(const vec<db> &a) const { return sgn(r - dis(a, o)); }//1 表示在内，0 表示在边上，-1 表示在外
	};
	template<> struct circle<ll>
	{
		vec<ll> a, b, c;
		short t;
		circle() : circle({0, 0}) { }
		circle(const vec<ll> &a) :a(a), t(1) { }
		circle(const vec<ll> &a, const vec<ll> &b) :a(a), b(b), t(2) { assert(a != b); }
		circle(const vec<ll> &x, const vec<ll> &y, const vec<ll> &z) :a(x), b(y), c(z), t(3)
		{
			assert(a != b && a != c && b != c);
			if ((b - a) * (c - a) < 0) swap(b, c);
		}
		circle(vector<vec<ll>> a)
		{
			int n = a.size(), i, j, k;
			shuffle(all(a), rnd);
			*this = circle(a[0]);
			for (i = 1; i < n; i++) if (cover(a[i]) < 0)
			{
				*this = circle(a[i]);
				for (j = 0; j < i; j++) if (cover(a[j]) < 0)
				{
					*this = circle(a[i], a[j]);
					for (k = 0; k < j; k++) if (cover(a[k]) < 0)
						*this = circle(a[i], a[j], a[k]);
				}
			}
		}
		int cover(const vec<ll> &p) const//1 表示在内，0 表示在边上，-1 表示在外
		{
			if (t == 1) return -(a != p);
			if (t == 2) return -sgn((a - p).dot(b - p));
			assert(t == 3);
			vec<ll> u = a - p, v = b - p, w = c - p;
			lll u2 = (lll)u.x * u.x + (lll)u.y * u.y;
			lll v2 = (lll)v.x * v.x + (lll)v.y * v.y;
			lll w2 = (lll)w.x * w.x + (lll)w.y * w.y;
			lll vw = (lll)v.x * w.y - (lll)v.y * w.x;
			lll wu = (lll)w.x * u.y - (lll)w.y * u.x;
			lll uv = (lll)u.x * v.y - (lll)u.y * v.x;
			return sgn(u2 * vw + v2 * wu + w2 * uv);
		}
	};
	tmpl vector<vec<db>> intersect(const circle<db> &c, const line<T> &l)
	{
		vec<db> o = (vec<db>)l.o, d = (vec<db>)l.d;
		vec<db> p = o + d * ((c.o - o).dot(d) / d.len2());
		db h = c.r * c.r - (p - c.o).len2();
		if (sgn(h) < 0) return { };
		if (!sgn(h)) return {p};
		d *= sqrt(h / d.len2());
		return {p - d, p + d};
	}
	tmpl vector<vec<db>> intersect(const line<T> &l, const circle<db> &c) { return intersect(c, l); }
	vector<vec<db>> intersect(const circle<db> &a, const circle<db> &b)
	{
		vec<db> d = b.o - a.o;
		db l = d.len();
		if (!sgn(l)) return { };
		db x = (a.r * a.r - b.r * b.r + l * l) / (2 * l);
		db h = a.r * a.r - x * x;
		if (sgn(h) < 0) return { };
		vec<db> p = a.o + d * (x / l);
		if (!sgn(h)) return {p};
		d = d.rotate_90() * (sqrt(h) / l);
		return {p - d, p + d};
	}
	vector<pair<line<db>, vec<db>>> tangent(const circle<db> &c, const vec<db> &p)
	{
		vector<pair<line<db>, vec<db>>> ans;
		vec<db> d = p - c.o;
		db z = d.len2(), h = z - c.r * c.r;
		if (sgn(h) < 0 || !sgn(z)) return ans;
		if (!sgn(h))
		{
			vec<db> t = c.o + d * (c.r / sqrt(z));
			ans.push_back({line<db>(t, t + d.rotate_90()), t});
			return ans;
		}
		vec<db> r = d.rotate_90();
		for (int s : {-1, 1})
		{
			vec<db> t = c.o + (d * (c.r * c.r) + r * (s * c.r * sqrt(h))) / z;
			ans.push_back({line<db>(p, t), t});
		}
		return ans;
	}
	vector<tuple<line<db>, vec<db>, vec<db>>> tangent(const circle<db> &a, const circle<db> &b)
	{
		vector<tuple<line<db>, vec<db>, vec<db>>> ans;
		vec<db> d = b.o - a.o;
		db z = d.len2();
		if (!sgn(z)) return ans;
		for (int o : {-1, 1})
		{
			db r = a.r - o * b.r, h = z - r * r;
			if (sgn(h) < 0) continue;
			h = sqrt(max<db>(0, h));
			for (int s : {-1, 1})
			{
				vec<db> v = (d * r + d.rotate_90() * (s * h)) / z;
				vec<db> x = a.o + v * a.r, y = b.o + v * (o * b.r);
				ans.push_back({sgn((x - y).len2()) == 0 ? line<db>(x, x + v.rotate_90()) : line<db>(x, y), x, y});
				if (!sgn(h)) break;
			}
		}
		return ans;
	}
	tmpl struct segment
	{
		vec<T> a, b;
		segment() { }
		segment(const vec<T> &o, const vec<T> &p) :a(o), b(p)
		{
			int s = sgn(a.x - b.x);
			if (s > 0 || !s && a.y > b.y) swap(a, b);
		}
		bool cover(const vec<T> &o) const { return sgn((o - a) * (b - a)) == 0 && sgn((o - a).dot(o - b)) <= 0; }
	};
	tmpl bool intersect(const segment<T> &m, const segment<T> &n)
	{
		auto a = n.b - n.a, b = m.b - m.a;
		auto d = n.a - m.a;
		if (sgn(n.b.x - m.a.x) < 0 || sgn(m.b.x - n.a.x) < 0) return 0;
		if (sgn(max(n.a.y, n.b.y) - min(m.a.y, m.b.y)) < 0 || sgn(max(m.a.y, m.b.y) - min(n.a.y, n.b.y)) < 0) return 0;
		return sgn(b * d) * sgn((n.b - m.a) * b) >= 0 && sgn(a * d) * sgn((m.b - n.a) * a) <= 0;
	}
	tmpl bool intersect(const segment<T> &m, const line<T> &n) { return sgn(n.d * (m.a - n.o)) * sgn(n.d * (m.b - n.o)) <= 0; }
	tmpl bool intersect(const line<T> &n, const segment<T> &m) { return intersect(m, n); }
	tmpl vector<vec<db>> intersect(const circle<db> &c, const segment<T> &s)
	{
		vector<vec<db>> ans;
		if (s.a == s.b) return c.cover((vec<db>)s.a) == 0 ? vector<vec<db>>{(vec<db>)s.a} : ans;
		segment<db> t((vec<db>)s.a, (vec<db>)s.b);
		for (auto p : intersect(c, line<db>(t.a, t.b))) if (t.cover(p)) ans.push_back(p);
		return ans;
	}
	tmpl vector<vec<db>> intersect(const segment<T> &s, const circle<db> &c) { return intersect(c, s); }
	tmpl db dis(const vec<T> &o, const segment<T> &l)
	{
		if (l.a == l.b) return dis(o, l.a);
		if (sgn((l.b - l.a).dot(o - l.a)) < 0 || sgn((l.a - l.b).dot(o - l.b)) < 0) return min(dis(o, l.a), dis(o, l.b));
		return dis(o, line(l.a, l.b));
	}
	tmpl db dis(const segment<T> &l, const vec<T> &o) { return dis(o, l); }
	tuple<vec<ll>, vec<ll>, lll, lll> nearest(const segment<ll> &s, const vec<ll> &p)
	{
		vec<ll> d = s.b - s.a;
		lll x = (lll)(p.x - s.a.x) * d.x + (lll)(p.y - s.a.y) * d.y;
		lll y = (lll)d.x * d.x + (lll)d.y * d.y;
		if (!y || x <= 0) return {s.a, d, 0, 1};
		if (x >= y) return {s.a, d, 1, 1};
		return {s.a, d, x, y};
	}
	vec<db> nearest(const segment<db> &s, const vec<db> &p)
	{
		vec<db> d = s.b - s.a;
		db y = d.len2(), x = (p - s.a).dot(d);
		if (!sgn(y) || x <= 0) return s.a;
		if (x >= y) return s.b;
		return s.a + d * (x / y);
	}
	tmpl db dis(const segment<T> &a, const segment<T> &b)
	{
		if (intersect(a, b)) return 0;
		return min({dis(a.a, b), dis(a.b, b), dis(b.a, a), dis(b.b, a)});
	}
	tmpl struct polygon
	{
		vector<vec<T>> p;
		polygon(const vector<vec<T>> &a = { }) :p(a) { }
		db peri() const//周长
		{
			int i, n = p.size();
			if (n == 0) return 0;
			db C = (p[n - 1] - p[0]).len();
			for (i = 1; i < n; i++) C += (p[i - 1] - p[i]).len();
			return C;
		}
		db area() const { return area2() * 0.5; }//面积
		T area2() const//两倍面积
		{
			int i, n = p.size();
			if (n == 0) return 0;
			T S = p[n - 1] * p[0];
			for (i = 1; i < n; i++) S += p[i - 1] * p[i];
			return abs(S);
		}
		int cover(const vec<T> &o) const//点是否在多边形内，-1 外 0 上 1 内
		{
			static uniform_int_distribution<ll> gen(1.2e9, 2e9);
			vec<T> t;
			t.x = gen(rnd); t.y = gen(rnd);
			segment<T> s(o, t);
			int i, n = p.size(), r = 0;
			for (i = 0; i < n; i++)
			{
				if (segment(p[i], p[(i + 1) % n]).cover(o)) return 0;
				r ^= intersect(s, segment(p[i], p[(i + 1) % n]));
			}
			return r ? 1 : -1;
		}
	};
	tmpl struct convex : polygon<T>
	{
		convex(vector<vec<T>> a)
		{
			auto &p = this->p;
			int n = a.size(), i;
			if (!n) return;
			p = a;
			for (i = 1; i < n; i++) if (p[i].x < p[0].x || p[i].x == p[0].x && p[i].y < p[0].y) swap(p[0], p[i]);
			a.resize(0); a.reserve(n);
			for (i = 1; i < n; i++) if (p[i] != p[0]) a.push_back(p[i] - p[0]);
			sort(all(a));
			for (i = 0; i < a.size(); i++) a[i] += p[0];
			vec<T> *st = p.data() - 1;
			int tp = 1;
			for (auto &v : a)
			{
				while (tp > 1 && sgn((st[tp] - st[tp - 1]) * (v - st[tp - 1])) <= 0) --tp;
				st[++tp] = v;
			}
			p.resize(tp);
		}
		int cover(const vec<T> &o) const//点是否在凸包内，-1 外 0 上 1 内
		{
			const auto &p = this->p;
			if (sgn(o.x - p[0].x) < 0 || sgn(o.x - p[0].x) == 0 && sgn(o.y - p[0].y) < 0) return -1;
			if (o == p[0]) return 0;
			if (p.size() == 1) return -1;
			int tmp = sgn((o - p[0]) * (p[1] - p[0]));
			if (tmp == 0) return sgn(dis2(o, p[0]) - dis2(p[1], p[0])) <= 0 ? 0 : -1;
			tmp = sgn((o - p[0]) * (p.back() - p[0]));
			if (tmp == 0) return sgn(dis2(o, p[0]) - dis2(p.back(), p[0])) <= 0 ? 0 : -1;
			if (tmp < 0 || p.size() == 2) return -1;
			int x = upper_bound(1 + all(p), o, [&](const vec<T> &a, const vec<T> &b) { return sgn((a - p[0]) * (b - p[0])) > 0; }) - p.begin() - 1;
			tmp = sgn((o - p[x]) * (p[x + 1] - p[x]));
			if (tmp > 0) return -1;
			return  tmp < 0;
		}
		convex<T> operator+(const convex<T> &A) const
		{
			auto &p = this->p;
			int n = p.size(), m = A.p.size(), i, j;
			vector<vec<T>> a(n), b(m), c;
			for (i = 0; i + 1 < n; i++) a[i] = p[i + 1] - p[i];
			a[n - 1] = p[0] - p[n - 1];
			for (i = 0; i + 1 < m; i++) b[i] = A.p[i + 1] - A.p[i];
			b[m - 1] = A.p[0] - A.p[m - 1];
			c.reserve(n + m);
			c.push_back(p[0] + A.p[0]);
			for (i = j = 0; i < n && j < m;)
			{
				int t = sgn(a[i] * b[j]);
				if (t == 0) c.push_back(c.back() + a[i] + b[j]), ++i, ++j;
				else c.push_back(c.back() + (t > 0 ? a[i++] : b[j++]));
			}
			while (i < n) c.push_back(c.back() + a[i++]);
			while (j < m) c.push_back(c.back() + b[j++]);
			c.pop_back();
			convex<T> t({ });
			t.p = c;
			return t;
		}
	};
	tmpl pair<int, int> sector(const convex<T> &c, const vec<T> &o)//返回射线 p[0]->o 所在扇形的两个凸包下标
	{
		const auto &p = c.p;
		int n = p.size();
		if (!n) return {-1, -1};
		if (n == 1 || o == p[0]) return {0, 0};
		if (n == 2) return {0, 1};
		auto det = [&](int i) -> up<T> {
			return (up<T>)(p[i].x - p[0].x) * (o.y - p[0].y) - (up<T>)(p[i].y - p[0].y) * (o.x - p[0].x);
		};
		auto dot = [&](int i) -> up<T> {
			return (up<T>)(p[i].x - p[0].x) * (o.x - p[0].x) + (up<T>)(p[i].y - p[0].y) * (o.y - p[0].y);
		};
		int s = sgn(det(1));
		if (s < 0) return {0, 1};
		if (!s && sgn(dot(1)) >= 0) return {1, 1};
		s = sgn(det(n - 1));
		if (s > 0) return {n - 1, 0};
		if (!s && sgn(dot(n - 1)) >= 0) return {n - 1, n - 1};
		int l = 1, r = n - 1;
		while (l + 1 < r)
		{
			int mid = (l + r) >> 1;
			if (sgn(det(mid)) >= 0) l = mid;
			else r = mid;
		}
		if (!sgn(det(l)) && sgn(dot(l)) >= 0) return {l, l};
		if (!sgn(det(r)) && sgn(dot(r)) >= 0) return {r, r};
		return {l, r};
	}
	tmpl pair<pair<int, vec<T>>, pair<int, vec<T>>> tangent(const convex<T> &c, const vec<T> &o)
	{
		const auto &p = c.p;
		int n = p.size();
		if (!n) return {{-1, { }}, {-1, { }}};
		if (n == 1) return o == p[0] ? pair{pair{-1, vec<T>()}, pair{-1, vec<T>()}} : pair{pair{0, p[0]}, pair{0, p[0]}};
		if (n == 2)
		{
			if (segment<T>(p[0], p[1]).cover(o)) return {{-1, { }}, {-1, { }}};
			return {{0, p[0]}, {1, p[1]}};
		}
		auto id = [&](long long x) -> int {
			x %= n;
			if (x < 0) x += n;
			return x;
		};
		auto det = [&](const vec<T> &a, const vec<T> &b, const vec<T> &d) -> up<T> {
			return (up<T>)(b.x - a.x) * (d.y - a.y) - (up<T>)(b.y - a.y) * (d.x - a.x);
		};
		auto side = [&](int i) { return sgn(det(p[i], p[(i + 1) % n], o)); };
		auto visible = [&](long long i) { return side(id(i)) < 0; };
		vector<int> cand;
		auto add = [&](int x) {
			x = id(x);
			if (find(all(cand), x) == cand.end()) cand.push_back(x);
		};
		auto [x, y] = sector(c, o);
		for (int i = -4; i <= 4; i++) add(x + i), add(y + i);
		int e = -1;
		for (int x : cand) if (side(x) < 0) { e = x; break; }
		if (e == -1) return {{-1, { }}, {-1, { }}};
		long long L, R;
		if (!visible(0) && !visible(n - 1))
		{
			long long l = 0, r = e;
			while (l < r)
			{
				long long mid = (l + r) >> 1;
				if (visible(mid)) r = mid;
				else l = mid + 1;
			}
			L = l;
			l = e; r = n - 1;
			while (l < r)
			{
				long long mid = (l + r + 1) >> 1;
				if (visible(mid)) l = mid;
				else r = mid - 1;
			}
			R = l;
		}
		else if (visible(0) && !visible(n - 1))
		{
			L = 0;
			long long l = 0, r = n - 1;
			while (l < r)
			{
				long long mid = (l + r + 1) >> 1;
				if (visible(mid)) l = mid;
				else r = mid - 1;
			}
			R = l;
		}
		else if (!visible(0) && visible(n - 1))
		{
			R = n - 1;
			long long l = 0, r = n - 1;
			while (l < r)
			{
				long long mid = (l + r) >> 1;
				if (visible(mid)) r = mid;
				else l = mid + 1;
			}
			L = l;
		}
		else
		{
			int f = -1;
			for (int x : cand) if (!visible(x)) { f = id(x); break; }
			for (int i = 1; f == -1 && i < n; i <<= 1)
			{
				if (!visible(i)) f = i;
				else if (!visible(n - 1 - i)) f = n - 1 - i;
			}
			if (f == -1 && !visible(n / 2)) f = n / 2;
			if (f == -1) return {{-1, { }}, {-1, { }}};
			long long l = 0, r = f;
			while (l < r)
			{
				long long mid = (l + r) >> 1;
				if (!visible(mid)) r = mid;
				else l = mid + 1;
			}
			R = l - 1;
			l = f; r = n - 1;
			while (l < r)
			{
				long long mid = (l + r + 1) >> 1;
				if (!visible(mid)) l = mid;
				else r = mid - 1;
			}
			L = l + 1;
		}
		int R0 = id(R + 1);
		int L0 = id(L);
		return {{R0, p[R0]}, {L0, p[L0]}};
	}
	tmpl struct half_plane//默认左侧
	{
		vec<T> o, d;
		operator half_plane<ll>() const { return {(vec<ll>)o, (vec<ll>)(o + d)}; }
		operator half_plane<db>() const { return {(vec<db>)o, (vec<db>)(o + d)}; }
		half_plane() { }
		half_plane(const vec<T> &a, const vec<T> &b) :o(a), d(b - a) { }
		bool operator<(const half_plane<T> &a) const
		{
			int p = quad(d), q = quad(a.d);
			if (p != q) return p < q;
			p = sgn(d * a.d);
			if (p) return p > 0;
			return sgn(d * (a.o - o)) > 0;
		}
	};
	tmpl ostream &operator<<(ostream &cout, half_plane<T> &m) { return cout << m.o << " | " << m.d; }
	tmpl vec<db> intersect(const half_plane<T> &m, const half_plane<T> &n)
	{
		if (!sgn(m.d * n.d)) return sgn(m.d * (n.o - m.o)) ? npos : apos;
		return (vec<db>)m.o + (n.o - m.o) * n.d / (db)(m.d * n.d) * (vec<db>)m.d;
	}
	const db inf = 1e18;
	convex<db> intersect(vector<half_plane<db>> a)
	{
		db I = inf;
		a.push_back({{-I, -I}, {I, -I}});
		a.push_back({{I, -I}, {I, I}});
		a.push_back({{I, I}, {-I, I}});
		a.push_back({{-I, I}, {-I, -I}});
		sort(all(a));
		int n = a.size(), i, h = 0, t = -1;
		vector<half_plane<db>> q(n);
		vector<vec<db>> p(n);
		for (i = 0; i < n; i++) if (i == n - 1 || sgn(a[i].d * a[i + 1].d))
		{
			auto x = (half_plane<db>)a[i];
			while (h < t && sgn((p[t - 1] - x.o) * x.d) >= 0) --t;
			while (h < t && sgn((p[h] - x.o) * x.d) >= 0) ++h;
			q[++t] = x;
			if (h < t) p[t - 1] = intersect(q[t - 1], q[t]);
		}
		while (h < t && sgn((p[t - 1] - q[h].o) * q[h].d) >= 0) --t;
		if (h == t) return convex<db>(vector<vec<db>>(0));
		p[t] = intersect(q[h], q[t]);
		return convex<db>(vector<vec<db>>(p.begin() + h, p.begin() + t + 1));
	}
	tmpl pair<int, int> closest_pair(const vector<vec<T>> &a)
	{
		int n = a.size(), i;
		assert(n >= 2);
		vector<pair<vec<T>, int>> b(n);
		for (i = 0; i < n; i++) b[i] = {a[i], i};
		sort(all(b), [&](auto u, auto v) {
			if (u.first.x != v.first.x) return u.first.x < v.first.x;
			return u.first.y < v.first.y;
		});
		tuple<T, int, int> ans = {dis2(a[0], a[1]), 0, 1};
		set<pair<T, int>> s;
		int j = 0;
		for (auto [v, i] : b)
		{
			auto [x, y] = v;
			T d = sqrtl(get<0>(ans));
			if (d == 0) break;
			for (auto it = s.lower_bound({y - d, 0}); it != s.end() && it->first <= y + d; ++it)
				cmin(ans, tuple{dis2(a[it->second], v), i, it->second});
			s.emplace(v.y, i);
			while (b[j].first.x < v.x - d) s.erase({b[j].first.y, b[j].second}), ++j;
		}
		return {get<1>(ans), get<2>(ans)};
	}
	tmpl pair<int, int> furthest_pair(const vector<vec<T>> &a)
	{
		int n = a.size(), i, j;
		assert(n >= 2);
		auto b = convex(a).p;
		int m = b.size();
		if (m == 1) return {0, 1};
		b.push_back(b[0]);
		tuple<T, int, int> ans{dis2(b[0], b[1]), 0, 1};
		for (i = 0, j = 1; i < m; i++)
		{
			while (abs((b[i + 1] - b[i]) * (b[j] - b[i])) < abs((b[i + 1] - b[i]) * (b[(j + 1) % m] - b[i]))) j = (j + 1) % m;
			cmax(ans, tuple{dis2(b[i], b[j]), i, j});
			cmax(ans, tuple{dis2(b[i + 1], b[j]), i + 1, j});
		}
		auto [_, j1, j2] = ans;
		int i1, i2;
		for (i1 = 0; i1 < n; i1++) if (a[i1] == b[j1]) break;
		for (i2 = 0; i2 < n; i2++) if (i2 != i1 && a[i2] == b[j2]) break;
		return {i1, i2};
	}
	tmpl array<vec<db>, 4> rectangle_cover(const vector<vec<T>> &a)
	{
		const auto &p = convex(a).p;
		int n = p.size(), m = n * 4, i, j, k, l;
		if (n <= 2) return {O, O, O, O};
		vector<vec<T>> b(m);
		for (i = 0; i < m; i++) b[i] = p[i % n];
		tuple<db, int, int, int, int> tmp{inf, 0, 0, 0, 0};
		for (i = j = k = l = 0; i < n * 2; i++)
		{
			cmax(j, i + 1);
			auto d = b[i + 1] - b[i];
			while (d.dot(b[j] - b[i]) < d.dot(b[j + 1] - b[i])) ++j;
			while (j > i && d.dot(b[j] - b[i]) < d.dot(b[j - 1] - b[i])) --j;
			cmax(k, j);
			while (abs(d * (b[k] - b[i])) < abs(d * (b[k + 1] - b[i]))) ++k;
			while (k > j && abs(d * (b[k] - b[i])) < abs(d * (b[k - 1] - b[i]))) --k;
			cmax(l, k);
			while (d.dot(b[l] - b[i]) > d.dot(b[l + 1] - b[i])) ++l;
			while (l > k && d.dot(b[l] - b[i]) > d.dot(b[l - 1] - b[i])) --l;
			assert(l + 1 < m);
			if (i >= n) cmin(tmp, tuple{(db)(b[j] - b[l]).dot(d) * abs((b[k] - b[i]) * d) / d.len2(), i, j, k, l});
		}
		tie(ignore, i, j, k, l) = tmp;
		auto d = b[i + 1] - b[i], rd = d.rotate_90();
		line l1(b[i], b[i] + d), l2(b[j], b[j] + rd), l3(b[k], b[k] + d), l4(b[l], b[l] + rd);
		return {intersect(l1, l2), intersect(l2, l3), intersect(l3, l4), intersect(l4, l1)};
	}
	// 直线包络要求 d.x>0：convex_down 取 max y，convex_up 取 min y，活动段从左到右。
	tmpl vector<line<T>> convex_up(vector<line<T>> a)
	{
		for (auto &t : a) t.o.y = -t.o.y, t.d.y = -t.d.y;
		a = convex_down(a);
		for (auto &t : a) t.o.y = -t.o.y, t.d.y = -t.d.y;
		return a;
	}
	tmpl vector<line<T>> convex_down(vector<line<T>> a)
	{
		sort(all(a), [&](const auto &u, const auto &v) {
			int t = sgn(u.d * v.d);
			return t ? t > 0 : sgn((u.o - v.o) * v.d) > 0;
		});
		vector<line<T>> b;
		int tp = -1;
		for (auto t : a)
		{
			while (tp >= 0 && sgn(b[tp].d * t.d) == 0) --tp, b.pop_back();
			while (tp >= 1 && sgn((up<T>)((b[tp].o - t.o) * b[tp].d) * (t.d * b[tp - 1].d) - (up<T>)((b[tp - 1].o - t.o) * b[tp - 1].d) * (t.d * b[tp].d)) <= 0)
				--tp, b.pop_back();
			++tp; b.push_back(t);
		}
		return b;
	}
	tmpl vector<vec<T>> convex_down(vector<vec<T>> a)
	{
		sort(all(a), [&](const auto &u, const auto &v) {
			int t = sgn(u.x - v.x);
			if (t) return t < 0;
			return u.y > v.y;
		});
		vector<vec<T>> b;
		int tp = -1;
		for (auto t : a)
		{
			while (tp >= 0 && sgn(b[tp].x - t.x) == 0) --tp, b.pop_back();
			while (tp >= 1 && sgn((t - b[tp]) * (t - b[tp - 1])) >= 0)
				--tp, b.pop_back();
			++tp; b.push_back(t);
		}
		return b;
	}
	tmpl vector<vec<T>> convex_up(vector<vec<T>> a)
	{
		for (auto &t : a) t.y = -t.y;
		a = convex_down(a);
		for (auto &t : a) t.y = -t.y;
		return a;
	}
	tmpl vector<vec<db>> to_vec(const vector<line<T>> &a)
	{
		int n = a.size(), i;
		vector<vec<db>> b(n - 1);
		for (i = 0; i < n - 1; i++) b[i] = intersect(a[i], a[i + 1]);
		return b;
	}
	tmpl T find_max(const vector<vec<T>> &a, T kx, T ky)//要求上凸且 ky>0
	{
		vec<T> p = {kx, ky};
		int l = 0, r = a.size() - 1, mid;
		while (l < r)
		{
			mid = (l + r) / 2;
			if (a[mid].dot(p) < a[mid + 1].dot(p)) l = mid + 1;
			else r = mid;
		}
		return max({a[l].dot(p), a[0].dot(p), a.back().dot(p)});
	}
	tmpl T find_min(const vector<vec<T>> &a, T kx, T ky)//要求下凸且 ky<0
	{
		vec<T> p = {kx, ky};
		int l = 0, r = a.size() - 1, mid;
		while (l < r)
		{
			mid = (l + r) / 2;
			if (a[mid].dot(p) > a[mid + 1].dot(p)) l = mid + 1;
			else r = mid;
		}
		return min({a[l].dot(p), a[0].dot(p), a.back().dot(p)});
	}
	tmpl T max_subset_sum(const vector<vec<T>> &a)
	{
		int n = a.size(), i;
		function<convex<T>(int, int)> dfs = [&](int l, int r) {
			if (l + 1 == r) return convex<T>({vec<T>(0, 0), a[l]});
			int mid = (l + r) / 2;
			return dfs(l, mid) + dfs(mid, r);
		};
		const auto &p = dfs(0, n).p;
		T ans = 0;
		for (auto t : p) ans = max(ans, t.len2());
		return ans;
	}
	template<class T> struct dynamic_convex//下凸
	{
		set < vec<T>, decltype([](const vec<T> &a, const vec<T> &b) {
			return sgn(a.x - b.x) < 0;
		}) > s;
		void check(auto it)
		{
			decltype(it) jt, kt;
			if (it != s.begin())
			{
				jt = prev(it);
				if (jt != s.begin())
				{
					kt = prev(jt);
					while (sgn((*it - *kt) * (*jt - *kt)) >= 0)
					{
						s.erase(jt);
						if (kt == s.begin()) break;
						jt = kt--;
					}
				}
			}
			jt = next(it);
			if (jt != s.end())
			{
				kt = next(jt);
				while (kt != s.end() && sgn((*kt - *it) * (*jt - *it)) >= 0)
					s.erase(jt), jt = kt++;
			}
		}
		void insert(const vec<T> &p)
		{
			auto it = s.lower_bound(p);
			if (it == s.end() || sgn(s.begin()->x - p.x) > 0) it = s.insert(it, p);
			else if (sgn(it->x - p.x) == 0) cmin(it->y, p.y);
			else
			{
				auto l = *prev(it);
				if (sgn((p - l) * (*it - l)) > 0) it = s.insert(it, p);
			}
			check(it);
		}
		int cover(const vec<T> &p)//在凸壳区域以上返回 1，在凸壳上返回 0，其余返回 -1。
		{
			if (s.size() == 0) return -1;
			if (sgn(p.x - s.begin()->x) < 0 || sgn(p.x - s.rbegin()->x) > 0) return -1;
			auto it = s.lower_bound(p);
			if (sgn(it->x - p.x) == 0) return sgn(p.y - it->y);
			auto l = *prev(it);
			return sgn((*it - l) * (p - l));
		}
	};
	template<class T> vector<array<int, 3>> delaunay(const vector<vec<T>> &a)
	{
		int n0 = a.size();
		if (n0 < 3) return { };
		vector<int> id(n0);
		iota(all(id), 0);
		sort(all(id), [&](int i, int j) {
			auto [x1, y1] = a[i];
			auto [x2, y2] = a[j];
			if (x1 != x2) return x1 < x2;
			return y1 < y2;
		});
		id.erase(unique(all(id), [&](int i, int j) {
			auto [x1, y1] = a[i];
			auto [x2, y2] = a[j];
			return x1 == x2 && y1 == y2;
		}), id.end());
		int n = id.size();
		if (n < 3) return { };
		struct Q { int rot, o, p = -1; };
		vector<Q> e; vector<int> del;
		e.reserve(n * 16); del.reserve(n * 4);
		auto mk = [&](int u, int v) {
			int xy;
			if (del.size()) xy = del.back(), del.pop_back();
			else xy = e.size(), e.resize(xy + 4);
			e[xy].rot = xy + 1; e[xy + 1].rot = xy + 2; e[xy + 2].rot = xy + 3; e[xy + 3].rot = xy;
			e[xy].p = u; e[xy + 2].p = v; e[xy + 1].p = e[xy + 3].p = -1;
			e[xy].o = xy; e[xy + 1].o = xy + 3; e[xy + 2].o = xy + 2; e[xy + 3].o = xy + 1;
			return xy;
		};
		auto splice = [&](int x, int y) {
			swap(e[e[e[x].o].rot].o, e[e[e[y].o].rot].o);
			swap(e[x].o, e[y].o);
		};
		auto connect = [&](int x, int y) {
			int xy = mk(e[x ^ 2].p, e[y].p);
			splice(xy, e[e[e[x].rot ^ 2].o].rot);
			splice(xy ^ 2, y);
			return xy;
		};
		auto erase = [&](int xy) {
			splice(xy, e[e[e[xy].rot].o].rot);
			splice(xy ^ 2, e[e[e[xy ^ 2].rot].o].rot);
			xy = xy >> 2 << 2;
			e[xy].p = -1;
			del.push_back(xy);
		};
		auto solve = [&](auto &&self, int l, int r) -> pair<int, int> {
			if (r - l == 2)
			{
				int xy = mk(id[l], id[l + 1]);
				return {xy, xy ^ 2};
			}
			if (r - l == 3)
			{
				int xy = mk(id[l], id[l + 1]), yz = mk(id[l + 1], id[l + 2]);
				splice(xy ^ 2, yz);
				int s = sgn((a[id[l + 1]] - a[id[l]]) * (a[id[l + 2]] - a[id[l]]));
				if (s > 0)
				{
					connect(yz, xy);
					return {xy, yz ^ 2};
				}
				else if (s < 0)
				{
					int zx = connect(yz, xy);
					return {zx ^ 2, zx};
				}
				else return {xy, yz ^ 2};
			}
			int m = l + r >> 1;
			auto [lo, li] = self(self, l, m); auto [ri, ro] = self(self, m, r);
			while (1)
			{
				if (sgn((a[e[li].p] - a[e[ri].p]) * (a[e[li ^ 2].p] - a[e[ri].p])) > 0)
					li = e[e[e[li].rot ^ 2].o].rot;
				else if (sgn((a[e[ri ^ 2].p] - a[e[li].p]) * (a[e[ri].p] - a[e[li].p])) > 0)
					ri = e[ri ^ 2].o;
				else break;
			}
			int bs = connect(ri ^ 2, li);
			if (e[li].p == e[lo].p) lo = bs ^ 2;
			if (e[ri].p == e[ro].p) ro = bs;
			while (1)
			{
				int u = e[bs ^ 2].p, v = e[bs].p, lc = e[bs ^ 2].o;
				bool vl = sgn((a[v] - a[u]) * (a[e[lc ^ 2].p] - a[u])) > 0;
				if (vl)
				{
					while (1)
					{
						int t = e[lc].o, x = e[t ^ 2].p;
						if (sgn((a[v] - a[u]) * (a[x] - a[u])) <= 0 ||
							circle<T>(a[u], a[v], a[e[lc ^ 2].p]).cover(a[x]) <= 0) break;
						erase(lc);
						lc = t;
					}
				}
				int rc = e[e[e[bs].rot].o].rot;
				bool vr = sgn((a[v] - a[u]) * (a[e[rc ^ 2].p] - a[u])) > 0;
				if (vr)
				{
					while (1)
					{
						int t = e[e[e[rc].rot].o].rot, x = e[t ^ 2].p;
						if (sgn((a[v] - a[u]) * (a[x] - a[u])) <= 0 ||
							circle<T>(a[u], a[v], a[e[rc ^ 2].p]).cover(a[x]) <= 0) break;
						erase(rc);
						rc = t;
					}
				}
				if (!vl && !vr) break;
				bool cr = !vl || vr && circle<T>(a[e[lc ^ 2].p], a[e[lc].p], a[e[rc].p]).cover(a[e[rc ^ 2].p]) > 0;
				if (cr) bs = connect(rc, bs ^ 2);
				else bs = connect(bs ^ 2, lc ^ 2);
			}
			return {lo, ro};
		};
		solve(solve, 0, n);
		vector<pair<int, int>> eg; int sz = e.size();
		eg.reserve(sz / 4);
		for (int i = 0; i < sz; i += 4) if (e[i].p != -1)
		{
			int u = e[i].p, v = e[i ^ 2].p;
			if (u == -1 || v == -1 || u == v) continue;
			if (u > v) swap(u, v);
			eg.push_back({u, v});
		}
		sort(all(eg)); eg.erase(unique(all(eg)), eg.end());
		int m = eg.size();
		vector<vector<pair<int, int>>> g(n0); vector<int> deg(n0);
		for (auto [u, v] : eg) deg[u]++, deg[v]++;
		for (int i = 0; i < n0; i++) g[i].reserve(deg[i]);
		vector<int> from(m * 2), to(m * 2), nxt(m * 2), pos(m * 2);
		for (int i = 0; i < m; i++)
		{
			auto [u, v] = eg[i];
			from[i * 2] = u; to[i * 2] = v;
			from[i * 2 + 1] = v; to[i * 2 + 1] = u;
			g[u].push_back({v, i * 2});
			g[v].push_back({u, i * 2 + 1});
		}
		for (int u = 0; u < n0; u++)
		{
			sort(all(g[u]), [&](auto x, auto y) {
				vec<T> a1 = a[x.first] - a[u], a2 = a[y.first] - a[u];
				int h1 = sgn(a1.y) > 0 || !sgn(a1.y) && sgn(a1.x) > 0;
				int h2 = sgn(a2.y) > 0 || !sgn(a2.y) && sgn(a2.x) > 0;
				if (h1 != h2) return h1 > h2;
				int s = sgn(a1 * a2);
				if (s) return s > 0;
				return a1.len2() < a2.len2();
			});
			for (int j = 0; j < (int)g[u].size(); j++) pos[g[u][j].second] = j;
		}
		for (int i = 0; i < m * 2; i++)
		{
			auto &cur = g[to[i]];
			int sz = cur.size();
			nxt[i] = cur[(pos[i ^ 1] + sz - 1) % sz].second;
		}
		vector<char> vis(m * 2);
		vector<array<int, 3>> trs;
		vector<int> f;
		trs.reserve(m); f.reserve(16);
		for (int t = 0; t < m * 2; t++)
		{
			if (vis[t]) continue;
			f.clear();
			int cur = t; bool flg = false;
			while (1)
			{
				vis[cur] = true;
				f.push_back(from[cur]);
				cur = nxt[cur];
				if (cur == t) { flg = true; break; }
				if ((int)f.size() > m * 2) break;
			}
			int sz = f.size();
			if (!flg || sz < 3) continue;
			up<T> ss = 0;
			for (int i = 0; i < sz; i++)
			{
				const auto &p = a[f[i]];
				const auto &o = a[f[(i + 1) % sz]];
				ss += (up<T>)p.x * o.y - (up<T>)p.y * o.x;
			}
			if (sgn(ss) <= 0) continue;
			for (int i = 1; i + 1 < sz; i++)
				if (sgn((a[f[i]] - a[f[0]]) * (a[f[i + 1]] - a[f[0]])) > 0)
					trs.push_back({f[0], f[i], f[i + 1]});
		}
		return trs;
	}
	struct union_set
	{
		int n;
		vector<int> f;
		union_set() { }
		union_set(int n) :n(n), f(n)
		{
			iota(all(f), 0);
		}
		int getf(int u) { return f[u] == u ? u : f[u] = getf(f[u]); }
		bool merge(int u, int v)
		{
			u = getf(u); v = getf(v);
			if (u == v) return 0;
			f[u] = v;
			return 1;
		}
		bool connected(int u, int v) { return getf(u) == getf(v); }
	};
	template<class T> vector<pair<int, int>> euclidean_mst(const vector<vec<T>> &a)
	{
		int n = a.size(), i;
		if (n <= 1) return { };
		vector<pair<int, int>> ans;
		ans.reserve(n - 1);
		auto tr = geo::delaunay(a);
		if (!tr.size())
		{
			vector<int> id(n);
			iota(all(id), 0);
			sort(all(id), [&](int x, int y) { return pair{a[x].x, a[x].y} < pair{a[y].x, a[y].y}; });
			for (i = 1; i < n; i++) ans.push_back({id[i - 1], id[i]});
			return ans;
		}
		vector<tuple<T, int, int>> eg;
		eg.reserve(tr.size() * 3 + n);
		vector<int> id(n);
		iota(all(id), 0);
		sort(all(id), [&](int x, int y) { return pair{a[x].x, a[x].y} < pair{a[y].x, a[y].y}; });
		for (i = 1; i < n; i++) if (a[id[i]] == a[id[i - 1]]) eg.push_back({0, id[i - 1], id[i]});
		for (auto [x, y, z] : tr)
		{
			eg.push_back({dis2(a[x], a[y]), x, y});
			eg.push_back({dis2(a[y], a[z]), y, z});
			eg.push_back({dis2(a[z], a[x]), z, x});
		}
		sort(all(eg));
		union_set s(n);
		for (auto [z, x, y] : eg) if (s.merge(x, y)) ans.push_back({x, y});
		return ans;
	}
	vector<int> furthest_vertices(const convex<ll> &c)//凸包版：返回 c.p 中的最远顶点下标，并列任取，O(n)
	{
		const auto &p = c.p;
		int n = p.size();
		if (!n) return { };
		if (n == 1) return {0};
		if (n == 2) return {1, 0};
		auto d2 = [&](const vec<ll> &a, const vec<ll> &b) -> lll {
			lll x = (lll)a.x - b.x, y = (lll)a.y - b.y;
			return x * x + y * y;
		};
		auto area = [&](int i, int j, int k) -> lll {
			lll x = (lll)p[j].x - p[i].x, y = (lll)p[j].y - p[i].y;
			lll u = (lll)p[k].x - p[i].x, v = (lll)p[k].y - p[i].y;
			lll t = x * v - y * u;
			return t < 0 ? -t : t;
		};
		// 旋转卡壳找一条直径
		int A = 0, B = 1, j = 1;
		lll best = d2(p[A], p[B]);
		auto upd = [&](int x, int y) {
			lll d = d2(p[x], p[y]);
			if (d > best) best = d, A = x, B = y;
		};
		for (int i = 0; i < n; i++)
		{
			int ni = (i + 1) % n;
			while (area(i, ni, (j + 1) % n) > area(i, ni, j))
				j = (j + 1) % n;
			upd(i, j); upd(ni, j);
			int nj = (j + 1) % n;
			if (area(i, ni, nj) == area(i, ni, j))
				upd(i, nj), upd(ni, nj);
		}
		// 将 A 旋转到 0，两条凸链是 [0,m] 和 [m,n]
		int m = (B - A + n) % n;
		vector<vec<ll>> q(n + 1);
		for (int i = 0; i < n; i++) q[i] = p[(A + i) % n];
		q[n] = q[0];
		vector<int> opt(n, -1), ans(n, -1);
		ans[0] = m; ans[m] = 0;
		function<void(const vector<int> &, const vector<int> &)> smawk =
			[&](const vector<int> &rows, const vector<int> &cols) {
			if (rows.empty()) return;
			vector<int> keep;
			for (int col : cols)
			{
				while (!keep.empty() &&
					d2(q[rows[keep.size() - 1]], q[col]) >=
					d2(q[rows[keep.size() - 1]], q[keep.back()]))
					keep.pop_back();
				if (keep.size() < rows.size())
					keep.push_back(col);
			}
			vector<int> odd;
			for (int i = 1; i < (int)rows.size(); i += 2)
				odd.push_back(rows[i]);
			smawk(odd, keep);
			int lo = 0, up = 0;
			for (int i = 0; i < (int)rows.size(); i += 2)
			{
				int hi = (int)keep.size() - 1;
				if (i + 1 < (int)rows.size())
				{
					while (keep[up] != opt[rows[i + 1]]) ++up;
					hi = up;
				}
				int pos = lo;
				for (int k = lo + 1; k <= hi; k++)
					if (d2(q[rows[i]], q[keep[k]]) >=
						d2(q[rows[i]], q[keep[pos]]))
						pos = k;
				opt[rows[i]] = keep[pos];
				lo = pos;
			}
		};
		auto solve = [&](int rl, int rr, int cl, int cr) {
			if (rl > rr) return;
			vector<int> rows(rr - rl + 1), cols(cr - cl + 1);
			iota(all(rows), rl);
			iota(all(cols), cl);
			smawk(rows, cols);
			for (int i : rows) ans[i] = opt[i] % n;
		};
		solve(1, m - 1, m, n);
		solve(m + 1, n - 1, 0, m);
		vector<int> res(n);
		for (int i = 0; i < n; i++)
			res[(A + i) % n] = (A + ans[i]) % n;
		return res;
	}
	namespace furthest_detail
	{
		using ull = unsigned long long;
		using u128 = __uint128_t;
		array<ull, 5> product(array<ull, 5> a)
		{
			array<ull, 5> r{1, 0, 0, 0, 0};
			for (ull f : a)
			{
				u128 carry = 0;
				for (ull &v : r)
				{
					u128 z = (u128)v * f + carry;
					v = (ull)z;
					carry = z >> 64;
				}
			}
			return r;
		}
		struct ear
		{
			int a, b, c;
			array<ull, 4> f; // 三条边长平方、叉积绝对值
			bool operator<(const ear &o) const
			{
				// R²=ab²*bc²*ca²/(4*cross²)，精确比较需要至多 320 位
				auto x = product({f[0], f[1], f[2], o.f[3], o.f[3]});
				auto y = product({o.f[0], o.f[1], o.f[2], f[3], f[3]});
				for (int i = 4; i >= 0; i--) if (x[i] != y[i]) return x[i] < y[i];
				return false;
			}
		};
		vector<array<int, 3>> triangulate(const vector<vec<ll>> &p)
		{
			int n = p.size();
			vector<int> pre(n), nxt(n);
			priority_queue<ear> q;
			auto d2 = [&](int a, int b) -> ull {
				lll x = (lll)p[a].x - p[b].x, y = (lll)p[a].y - p[b].y;
				return x * x + y * y;
			};
			auto push = [&](int b) {
				int a = pre[b], c = nxt[b];
				lll x = (lll)p[b].x - p[a].x, y = (lll)p[b].y - p[a].y;
				lll u = (lll)p[c].x - p[a].x, v = (lll)p[c].y - p[a].y;
				lll cross = x * v - y * u;
				q.push({a, b, c, {d2(a, b), d2(b, c), d2(c, a), (ull)(cross < 0 ? -cross : cross)}});
			};
			for (int i = 0; i < n; i++) pre[i] = (i + n - 1) % n, nxt[i] = (i + 1) % n;
			for (int i = 0; i < n; i++) push(i);
			vector<array<int, 3>> tr;
			// 最大半径耳的外接圆包含整个凸包，删耳得到最远 Delaunay 剖分
			for (int left = n; left > 3; left--)
			{
				while (pre[q.top().b] != q.top().a || nxt[q.top().b] != q.top().c) q.pop();
				auto [a, b, c, f] = q.top(); q.pop();
				tr.push_back({a, b, c});
				nxt[a] = c; pre[c] = a; pre[b] = -1;
				push(a); push(c);
			}
			int a = 0;
			while (pre[a] == -1) a++;
			tr.push_back({a, nxt[a], nxt[nxt[a]]});
			return tr;
		}
		struct rational
		{
			lll num, den;
		};
		inline int compare(rational a, rational b)
		{
			int sa = (a.num > 0) - (a.num < 0), sb = (b.num > 0) - (b.num < 0);
			if (sa != sb) return sa < sb ? -1 : 1;
			if (!sa) return 0;
			u128 an = a.num < 0 ? -a.num : a.num, ad = a.den;
			u128 bn = b.num < 0 ? -b.num : b.num, bd = b.den;
			int direction = sa;
			while (true)
			{
				u128 aq = an / ad, bq = bn / bd;
				if (aq != bq) return (aq < bq ? -1 : 1) * direction;
				an %= ad, bn %= bd;
				if (!an || !bn) return ((an > 0) - (bn > 0)) * direction;
				swap(an, ad), swap(bn, bd);
				direction = -direction;
			}
		}
		inline int linear(lll u, lll v, rational x)//sign(u-v*x)，以连分数比较避免交叉乘溢出
		{
			if (!v) return (u > 0) - (u < 0);
			int sign = v > 0 ? 1 : -1;
			if (v < 0) u = -u, v = -v;
			return sign * compare({u, v}, x);
		}
		struct edge
		{
			lll a, b, c; // 垂直平分线 a*x+b*y=c，b>0
			int upper;   // 线上方的最远点
		};
		struct query_y { ll y; };
		struct order
		{
			using is_transparent = void;
			const vector<edge> *e;
			const rational *x;
			bool operator()(int i, int j) const
			{
				const auto &u = (*e)[i], &v = (*e)[j];
				lll U = u.c * v.b - v.c * u.b, V = u.a * v.b - v.a * u.b;
				int c = linear(U, V, *x);
				if (c) return c < 0;
				return V != 0 ? V > 0 : i < j;
			}
			bool operator()(query_y q, int i) const
			{
				const auto &v = (*e)[i];
				return linear(v.c - v.b * q.y, v.a, *x) > 0;
			}
			bool operator()(int i, query_y q) const
			{
				const auto &v = (*e)[i];
				return linear(v.c - v.b * q.y, v.a, *x) < 0;
			}
		};
		// 严格逆时针凸包的最远点 Voronoi 图，离线扫描所有询问
		vector<int> sweep(const vector<vec<ll>> &p, const vector<array<int, 3>> &tr, const vector<vec<ll>> &q)
		{
			const int h = (int)p.size();
			assert(h >= 3);
			auto norm = [&](int i) { return (lll)p[i].x * p[i].x + (lll)p[i].y * p[i].y; };
			vector<rational> center(tr.size());
			map<pair<int, int>, array<int, 2>> incident;
			for (int i = 0; i < (int)tr.size(); ++i)
			{
				auto [a, b, c] = tr[i];
				lll bx = (lll)p[b].x - p[a].x, by = (lll)p[b].y - p[a].y;
				lll cx = (lll)p[c].x - p[a].x, cy = (lll)p[c].y - p[a].y;
				lll den = 2 * (bx * cy - by * cx);
				lll num = (bx * bx + by * by) * cy - (cx * cx + cy * cy) * by + p[a].x * den;
				if (den < 0) den = -den, num = -num;
				center[i] = {num, den};
				for (auto [u, v] : {pair{a, b}, pair{b, c}, pair{c, a}})
				{
					if (u > v) swap(u, v);
					auto [it, fresh] = incident.try_emplace({u, v}, array{i, -1});
					if (!fresh) it->second[1] = i;
				}
			}
			struct event { rational x; int kind, id; }; // 结束=0，开始=1，询问=2
			vector<event> events;
			vector<edge> edges;
			vector<int> initial;
			auto make = [&](int a, int b) {
				lll A = 2 * ((lll)p[b].x - p[a].x);
				lll B = 2 * ((lll)p[b].y - p[a].y), C = norm(b) - norm(a);
				int upper = p[a].y < p[b].y ? a : b;
				if (B < 0) A = -A, B = -B, C = -C;
				edges.push_back({A, B, C, upper});
				return (int)edges.size() - 1;
			};
			for (auto [sites, ids] : incident)
			{
				auto [a, b] = sites;
				if (p[a].y == p[b].y) continue; // 竖直 Voronoi 边取右极限即可
				if (ids[1] != -1)
				{
					rational l = center[ids[0]], r = center[ids[1]];
					int cmp = compare(l, r);
					if (!cmp) continue; // 外心横坐标相同
					if (cmp > 0) swap(l, r);
					int id = make(a, b);
					events.push_back({l, 1, id});
					events.push_back({r, 0, id});
				}
				else
				{
					if ((a + 1) % h != b) swap(a, b);
					assert((a + 1) % h == b);
					int id = make(a, b);
					rational x = center[ids[0]];
					if (p[a].y < p[b].y)
					{
						initial.push_back(id); // 左法向指向横坐标负方向
						events.push_back({x, 0, id});
					}
					else events.push_back({x, 1, id});
				}
			}
			for (int i = 0; i < (int)q.size(); ++i) events.push_back({{q[i].x, 1}, 2, i});
			if (events.empty()) return {};
			sort(events.begin(), events.end(), [](const event &a, const event &b) {
				int c = compare(a.x, b.x);
				return c != 0 ? c < 0 : tie(a.kind, a.id) < tie(b.kind, b.id);
			});
			rational x = events.front().x;
			x.num -= x.den;
			set<int, order> active(order{&edges, &x});
			vector<decltype(active)::iterator> position(edges.size());
			for (int i : initial) position[i] = active.insert(i).first;
			ll max_y = p[0].y;
			for (auto a : p) max_y = max(max_y, a.y);
			vector<int> bottom;
			for (int i = 0; i < h; ++i) if (p[i].y == max_y) bottom.push_back(i);
			auto distance = [&](int i, int j) {
				lll dx = (lll)q[i].x - p[j].x, dy = (lll)q[i].y - p[j].y;
				return dx * dx + dy * dy;
			};
			vector<int> answer(q.size());
			for (int l = 0, r; l < (int)events.size(); l = r)
			{
				for (r = l + 1; r < (int)events.size() && compare(events[l].x, events[r].x) == 0; ++r) {}
				// 先在旧横坐标删除结束的边；保留边不会在事件处交叉
				for (int i = l; i < r; ++i) if (events[i].kind == 0) active.erase(position[events[i].id]);
				x = events[l].x;
				for (int i = l; i < r; ++i) if (events[i].kind == 1) position[events[i].id] = active.insert(events[i].id).first;
				for (int i = l; i < r; ++i) if (events[i].kind == 2)
				{
					int j = events[i].id;
					auto it = active.upper_bound(query_y{q[j].y});
					if (it != active.begin()) answer[j] = edges[*prev(it)].upper;
					else
					{
						answer[j] = bottom[0];
						for (int v : bottom) if (distance(j, v) > distance(j, answer[j])) answer[j] = v;
					}
				}
			}
			return answer;
		}
	}
	vector<int> furthest_vertices(const polygon<ll> &s)//普通版：原输入下标，并列任取；|坐标|<=1e9，O(n log n)
	{
		const auto &p = s.p;
		int n = p.size();
		if (!n) return { };
		convex<ll> c(p);
		int h = c.p.size();
		map<pair<ll, ll>, int> id;
		for (int i = 0; i < n; i++) id.emplace(pair{p[i].x, p[i].y}, i);
		vector<int> idx(h), ans(n);
		for (int i = 0; i < h; i++) idx[i] = id.at({c.p[i].x, c.p[i].y});
		if (h <= 2)
		{
			auto d2 = [&](int i, int j) -> lll {
				lll x = (lll)p[i].x - c.p[j].x, y = (lll)p[i].y - c.p[j].y;
				return x * x + y * y;
			};
			for (int i = 0; i < n; i++) ans[i] = idx[h == 2 && d2(i, 1) > d2(i, 0)];
			return ans;
		}
		auto tr = furthest_detail::triangulate(c.p);
		ans = furthest_detail::sweep(c.p, tr, p);
		for (int &i : ans) i = idx[i];
		return ans;
	}
#undef tmpl
}
using geo::vec, geo::line, geo::circle, geo::convex, geo::polygon, geo::half_plane;
using geo::eps, geo::pi, geo::segment, geo::sgn, geo::dynamic_convex;
using Q = vec<ll>;
void read(db &x) { static string s; cin >> s; x = stod(s); }
template<typename T, typename... Args> void read(T &first, Args&... args) { read(first); read(args...); }

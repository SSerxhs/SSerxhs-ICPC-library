struct bigint;
int cmp(const bigint &a, const bigint &b);
struct bigint
{
	using ui = unsigned;
	using ull = unsigned long long;
	using lll = __uint128_t;
	const static ull sign = 1llu << 63;
	const static ull base = 1000000000;//内部压位；十六进制可改1ull<<28（16^7），length自动为7
	const static int output_base = 10;//同时控制输入和输出；十六进制改16，不能只改base
	const static int length = round(log(base) / log(output_base));
	static_assert(output_base == 10 || output_base == 16);
	static_assert(round(pow(output_base, length)) == base);
	const static int N = 1 << 23;
	bool neg;
	vector<ull> a;
private:
	template<ui p> static ui ksm(ui x, ui y)
	{
		ui r = 1;
		for (; y; y >>= 1, x = (ull)x * x % p)
			if (y & 1) r = (ull)r * x % p;
		return r;
	}
	template<ui p, ui g> static void ntt(vector<ui> &a, bool flg)
	{
		int n = a.size();
		assert(n <= N && (n & (n - 1)) == 0 && (p - 1) % n == 0);
		static vector<ui> w{0, 1};
		if (w.size() < n)
		{
			int m = w.size(); w.resize(n);
			for (int h = m; h < n; h *= 2)
			{
				ui wn = ksm<p>(g, (p - 1) / (h * 2));
				w[h] = 1;
				for (int j = 1; j < h; j++) w[h + j] = (ull)w[h + j - 1] * wn % p;
			}
		}
		if (!flg)//DIF
			for (int h = n / 2; h; h /= 2)
				for (int i = 0; i < n; i += h * 2)
					for (int j = 0; j < h; j++)
					{
						ui u = a[i + j], v = a[i + j + h];
						a[i + j] = u + v < p ? u + v : u + v - p;
						a[i + j + h] = (ull)(u >= v ? u - v : u + p - v) * w[h + j] % p;
					}
		else
		{
			//DIT，同根逆变换后反转
			for (int h = 1; h < n; h *= 2)
				for (int i = 0; i < n; i += h * 2)
					for (int j = 0; j < h; j++)
					{
						ui u = a[i + j], v = (ull)a[i + j + h] * w[h + j] % p;
						a[i + j] = u + v < p ? u + v : u + v - p;
						a[i + j + h] = u >= v ? u - v : u + p - v;
					}
			ui ni = ksm<p>(n, p - 2);
			for (auto &x : a) x = (ull)x * ni % p;
			reverse(a.begin() + 1, a.end());
		}
	}
	template<ui p, ui g> static vector<ui> mul(const vector<ull> &a, const vector<ull> &b, int n, bool sq)
	{
		vector<ui> f(n), h;
		for (int i = 0; i < a.size(); i++) f[i] = a[i] % p;
		ntt<p, g>(f, 0);
		if (!sq)
		{
			h.resize(n);
			for (int i = 0; i < b.size(); i++) h[i] = b[i] % p;
			ntt<p, g>(h, 0);
		}
		for (int i = 0; i < n; i++) f[i] = (ull)f[i] * (sq ? f[i] : h[i]) % p;
		ntt<p, g>(f, 1);
		f.resize(a.size() + b.size() - 1);
		return f;
	}
	static void add(vector<ull> &a, const vector<ull> &b)
	{
		int n = max(a.size(), b.size()), m = b.size();
		a.resize(n + 1);
		ull c = 0;
		for (int i = 0; i < n; i++)
		{
			ull s = a[i] + (i < m ? b[i] : 0) + c;
			a[i] = s % base, c = s / base;
		}
		a[n] = c; if (!c) a.pop_back();
	}
	static void sub(vector<ull> &a, const vector<ull> &b)
	{
		int n = a.size(), m = b.size(), i;
		for (i = 0; i < m; i++) if (!(a[i] & sign) && a[i] >= b[i]) a[i] -= b[i];
		else --a[i + 1], a[i] += base - b[i];
		for (; i < n && (a[i] & sign); i++) a[i] += base, --a[i + 1];
		while (a.size() > 1 && !a.back()) a.pop_back();
	}
	static bool less(const vector<ull> &a, const vector<ull> &b)
	{
		if (a.size() != b.size()) return a.size() < b.size();
		for (int i = a.size() - 1; i >= 0; i--) if (a[i] != b[i]) return a[i] < b[i];
		return 0;
	}
	static int cal(int x) { return 1 << __lg(max(x, 1) * 2 - 1); }
	static void trim(vector<ull> &x)
	{
		while (x.size() > 1 && !x.back()) x.pop_back();
		if (x.empty()) x.push_back(0);
	}
	static bool zero(const vector<ull> &x) { return x.size() == 1 && x[0] == 0; }
	static bigint get(vector<ull> x) { bigint r; r.a.swap(x); trim(r.a); return r; }
	static bigint shr(bigint x, int k)
	{
		if (k >= x.a.size()) return 0;
		x.a.erase(x.a.begin(), x.a.begin() + k);
		return x;
	}
	static void mul_u(vector<ull> &x, ull y)//归一化专用，0<y<base
	{
		ull c = 0;
		for (ull &v : x)
		{
			ull s = v * y + c;
			v = s % base, c = s / base;
		}
		if (c) x.push_back(c);
	}
	template<class T = lll> static ull div_u(vector<ull> &x, ull y)
	{
		T r = 0;
		for (int i = x.size() - 1; i >= 0; i--)
		{
			r = r * base + x[i];
			x[i] = r / y, r %= y;
		}
		trim(x); return (ull)r;
	}
	static pair<bigint, bigint> knuth(const bigint &a, const bigint &b)
	{
		vector<ull> u = a.a, v = b.a;
		trim(u); trim(v); assert(!zero(v));
		if (less(u, v)) return {0, get(move(u))};
		if (v.size() == 1)
		{
			ull r = div_u<ull>(u, v[0]);
			return {get(move(u)), bigint((ll)r)};
		}
		ull d = base / (v.back() + 1);
		if (d > 1) mul_u(u, d), mul_u(v, d);
		int n = v.size(), m = u.size() - n;
		u.push_back(0);
		vector<ull> q(m + 1);
		for (int j = m; j >= 0; j--)
		{
			ull s = u[j + n] * base + u[j + n - 1], k = min(s / v.back(), base - 1), r = s - k * v.back(), c = 0;
			while (r < base && k * v[n - 2] > r * base + u[j + n - 2]) --k, r += v.back();
			for (int i = 0; i < n; i++)
			{
				ull s = k * v[i] + c + base - 1 - u[j + i];
				c = s / base, u[j + i] = base - 1 - s % base;
			}
			if (u[j + n] < c)
			{
				--k; c = 0;
				for (int i = 0; i < n; i++)
				{
					ull s = u[j + i] + v[i] + c;
					c = s >= base, u[j + i] = s - c * base;
				}
			}
			q[j] = k;
		}
		u.resize(n);
		if (d > 1) div_u<ull>(u, d);
		return {get(move(q)), get(move(u))};
	}
	static bigint inv(const bigint &b, int k)
	{
		int st[32], sz = 0;
		for (int n = k; n > 4; n = (n + 3) / 2) st[sz++] = n;//倒推精度，避免末轮重复
		int m = b.a.size(), t = min(k, 4), lo = 0;
		while (!b.a[lo]) lo++;
		bigint x(1); x.a.insert(x.a.begin(), m + t, 0);
		x = knuth(x, b).first;//x<=base^(m+t)/b，误差<2
		while (sz)
		{
			int n = st[--sz], l = min(m, n + 4), s = l + 2 * t - n;
			bigint d = get(vector<ull>(b.a.end() - l, b.a.end()));
			if (lo < m - l) d += 1;//截断除数向上取整
			bigint y = d * (x * x);//2*x*base^(n-t)-ceil(d*x*x/base^s)
			bool ed = 0;
			for (int i = 0; i < min<int>(s, y.a.size()); i++) if (y.a[i]) { ed = 1; break; }
			y = shr(move(y), s);
			if (ed) y += 1;
			x += x; x.a.insert(x.a.begin(), n - t, 0); x -= y; t = n;
		}
		return x;
	}
	static pair<bigint, bigint> div_abs(const bigint &a, const bigint &b)
	{
		if (less(a.a, b.a)) return {0, a};
		int n = a.a.size(), m = b.a.size(), l = n - m + 1;
		if (min(m, l) <= 64 || 1ll * m * l <= 32ll * n * __lg(n)) return knuth(a, b);
		int k = l + 1, s = max(0, m - k);
		bigint q = get(vector<ull>(a.a.begin() + s, a.a.end()));
		q *= inv(b, k); q = shr(move(q), m + k - s);
		bigint r = a - q * b;
		if (r >= b) q += 1, r -= b;//商至多小1
		return {move(q), move(r)};
	}
public:
	bigint &operator+=(const bigint &o)
	{
		if (neg == o.neg) add(a, o.a);
		else if (less(a, o.a))
		{
			auto t = o.a; sub(t, a); a.swap(t); neg = o.neg;
		}
		else
		{
			sub(a, o.a);
			if (zero(a)) neg = 0;
		}
		return *this;
	}
	bigint &operator-=(const bigint &o)
	{
		if (this == &o)
		{
			a.assign(1, 0); neg = 0;
			return *this;
		}
		neg ^= 1; *this += o; neg ^= 1;
		if (zero(a)) neg = 0;
		return *this;
	}
	bigint &operator*=(const bigint &o)
	{
		neg ^= o.neg;
		int n = a.size(), m = o.a.size();
		if (min(n, m) <= 64)
		{
			vector<ull> c(n + m);
			constexpr ull lim = 4 * base * base;//限幅进位，避免内层除法；改base需重核ull中间量，不能直接用16^8
			for (int i = 0; i < n; i++)
				for (int j = 0; j < m; j++)
				{
					ull &v = c[i + j]; v += a[i] * o.a[j];
					if (v >= lim) v -= lim, c[i + j + 1] += 4 * base;
				}
			for (int i = 0; i < n + m - 1; i++) c[i + 1] += c[i] / base, c[i] %= base;
			a.swap(c);
		}
		else
		{
			constexpr ui p1 = 167772161, p2 = 469762049, p3 = 754974721;
			constexpr ull p12 = (ull)p1 * p2;
			static_assert((lll)(N / 2) * (base - 1) * (base - 1) < (lll)p12 * p3);//改base或N需保持CRT系数界；16^7可保留当前配置
			int k = cal(n + m - 1); assert(k <= N);
			bool sq = a == o.a;
			auto f = mul<p1, 3>(a, o.a, k, sq), g = mul<p2, 3>(a, o.a, k, sq), h = mul<p3, 11>(a, o.a, k, sq);
			static const ui r1 = ksm<p2>(p1, p2 - 2), r2 = ksm<p3>(p12 % p3, p3 - 2);
			a.resize(n + m - 1);
			lll c = 0;
			for (int i = 0; i < n + m - 1; i++)
			{
				ull x = (ull)(g[i] + p2 - f[i]) * r1 % p2, y = f[i] + p1 * x;
				ull z = (h[i] + p3 - y % p3) * r2 % p3;
				lll s = y + (lll)p12 * z + c;
				a[i] = s % base, c = s / base;
			}
			while (c) a.push_back(c % base), c /= base;
		}
		trim(a);
		if (zero(a)) neg = 0;
		return *this;
	}
	bigint &operator/=(ll x)//向零取整
	{
		ull y = x < 0 ? -ull(x) : ull(x);
		neg ^= x < 0; div_u(a, y);
		if (zero(a)) neg = 0;
		return *this;
	}
	bigint operator+(bigint o) const { return o += *this; }
	bigint operator-(bigint o) const { o -= *this; if (!zero(o.a)) o.neg ^= 1; return o; }
	bigint operator*(bigint o) const { return o *= *this; }
	bigint operator/(ll x) const { auto r = *this; return r /= x; }
	ll operator%(ll x) const
	{
		ull y = x < 0 ? -ull(x) : ull(x), r = 0;
		for (int i = (base % y == 0 ? 0 : a.size() - 1); i >= 0; i--) r = ((lll)r * base + a[i]) % y;
		return (ll)r * (neg ? -1 : 1);
	}
	bigint(ll x = 0) :neg(x < 0)
	{
		ull y = x < 0 ? -ull(x) : ull(x);
		do a.push_back(y % base); while (y /= base);
	}
	bool operator<(const bigint &o) const { return cmp(*this, o) < 0; }
	bool operator>(const bigint &o) const { return cmp(*this, o) > 0; }
	bool operator<=(const bigint &o) const { return cmp(*this, o) <= 0; }
	bool operator>=(const bigint &o) const { return cmp(*this, o) >= 0; }
	bool operator==(const bigint &o) const { return cmp(*this, o) == 0; }
	bool operator!=(const bigint &o) const { return cmp(*this, o) != 0; }
	static pair<bigint, bigint> div_mod(const bigint &a, const bigint &b)//O(n log n)，商向零取整，余数与被除数同号
	{
		assert(!zero(b.a));
		bigint x = a, y = b; x.neg = y.neg = 0;
		auto [q, r] = div_abs(x, y);
		q.neg = !zero(q.a) && (a.neg ^ b.neg);
		r.neg = !zero(r.a) && a.neg;
		return {move(q), move(r)};
	}
	bigint &operator/=(const bigint &o) { return *this = div_mod(*this, o).first; }
	bigint &operator%=(const bigint &o) { return *this = div_mod(*this, o).second; }
	bigint operator/(const bigint &o) const { return div_mod(*this, o).first; }
	bigint operator%(const bigint &o) const { return div_mod(*this, o).second; }
};
int cmp(const bigint &a, const bigint &b)
{
	if (a.neg != b.neg) return a.neg ? -1 : 1;
	int sign = a.neg ? -1 : 1;
	if (a.a.size() != b.a.size()) return (a.a.size() < b.a.size() ? -1 : 1) * sign;
	for (int i = a.a.size() - 1; i >= 0; i--) if (a.a[i] != b.a[i]) return (a.a[i] < b.a[i] ? -1 : 1) * sign;
	return 0;
}
istream &operator>>(istream &cin, bigint &x)//随output_base解析；十六进制可用A-F/a-f，不带0x前缀
{
	string s; cin >> s;
	static int mp[128], _ = [&]() {
		for (int i = '0'; i <= '9'; i++) mp[i] = i - '0';
		for (int i = 0; i < 26; i++) mp['a' + i] = mp['A' + i] = i + 10;
		return 0;
	}();
	x.neg = s[0] == '-'; x.a.clear();
	for (int i = s.size(); i > x.neg; i -= bigint::length)
	{
		bigint::ull v = 0;
		for (int j = max<int>(x.neg, i - bigint::length); j < i; j++)
			v = v * bigint::output_base + mp[s[j]];
		x.a.push_back(v);
	}
	while (x.a.size() > 1 && !x.a.back()) x.a.pop_back();
	if (x.a.size() == 1 && !x.a[0]) x.neg = 0;
	return cin;
}
ostream &operator<<(ostream &cout, const bigint &x)//随output_base分块输出；仅加hex不能转换十进制压位
{
	if (x.neg) cout << "-";
	if (bigint::output_base == 16) cout << hex << uppercase;
	int n = x.a.size() - 1;
	cout << setfill('0') << x.a[n];
	for (int i = n - 1; i >= 0; i--) cout << setw(bigint::length) << x.a[i];
	if (bigint::output_base == 16) cout << dec;
	return cout;
}
bigint abs(bigint x) { x.neg = 0; return x; }
bigint gcd(bigint x, bigint y)
{
	x.neg = y.neg = 0;
	if (x == 0) return y;
	if (y == 0) return x;
	int c1 = 0, c2 = 0;
	while (x % 2 == 0) x /= 2, ++c1;
	while (y % 2 == 0) y /= 2, ++c2;
	cmin(c1, c2);
	if (x > y) swap(x, y);
	while (x != y)
	{
		y -= x; y /= 2;
		while (y % 2 == 0) y /= 2;
		if (x > y) swap(x, y);
	}
	while (c1--) y *= 2;
	return y;
}
pair<bigint, bigint> div_mod(const bigint &x, const bigint &y) { return bigint::div_mod(x, y); }

int main()
{
	ios::sync_with_stdio(0); cin.tie(0);
	cout << fixed << setprecision(0);
	int T; cin >> T;
	while (T--)
	{
		bigint a, b;
		cin >> a >> b;
		cout << (a *= b) << '\n';
	}
}

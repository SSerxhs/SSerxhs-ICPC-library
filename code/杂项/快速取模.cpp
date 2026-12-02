ll fac_mod(int n, ll mod)//n >= 0，1 <= mod <= 2^32，保证 ans*i 不溢出 ll
{
	assert(n >= 0 && 0 < mod && mod <= (1ll << 32));
	__uint128_t brt = ((__uint128_t)1 << 64) / mod;
	ll ans = 1 % mod;
	for (ll i = 1; i <= n; i++)
	{
		ans *= i;
		ans = ans - mod * (brt * ans >> 64);
		while (ans >= mod) ans -= mod;//可以替换为 if，但据说会变慢。如果循环展开则需要替换
	}
	return ans;
}
struct barret
{
	ll p, m; //先 init(p)，1 <= p <= LLONG_MAX；m 为取模参数
	int c = 0;
	inline void init(ll t) {
		assert(t > 0);
		c = 48 + __lg(t), p = t;
		m = (ll((__uint128_t(1) << c) / t));
	}
	friend inline ll operator % (ll n, const barret &d)
	{ //0 <= n <= LLONG_MAX
		assert(n >= 0);
		ll r = n - ((__uint128_t(n) * d.m) >> d.c) * d.p;
		while (r >= d.p) r -= d.p;
		return r;
	}
} modp;

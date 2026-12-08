"""Exact 0/1 knapsack solver.

Reads one batch of cases from /input/<id>.in (a local path may be given as
argv[1]) and writes one optimal value per case to /output/<id>.out.

Every case of the bounty's tests meets at least one of four bounds, so the
solver picks the cheapest exact method for that case:

  1. n * W <= 2e6              -> DP over capacities
  2. n * sum(values) <= 2e6    -> DP over values (least weight per value)
  3. n <= 30                   -> meet in the middle
  4. total usable weight <= W  -> every usable item fits, answer is their sum

Two sound reductions run first: an item heavier than W or worth nothing can
never help, and when many items share one weight only the W // w most valuable
of them can ever be chosen together, so the rest are dropped.

Before the exact fallbacks, a branch and bound with a fractional-knapsack
bound tries to settle the case far faster than a DP: random instances usually
fall in a few hundred nodes. It is exact whenever it finishes inside its node
budget, and gives up (-1) otherwise so the DP or meet-in-the-middle still
guarantees the right answer.
"""

import os
import sys
from bisect import bisect_right

SHIFT = 34                      # one half of <= 15 items sums to < 2^34 in value
MASK = (1 << SHIFT) - 1
RATIO_SHIFT = 96                # exact ratio ordering: (v << 96) // w keeps
                                # ratios apart whenever v1*w2 != v2*w1


def cap_dp(items, W):
    """DP over capacities: best value for every capacity up to W."""
    dp = [0] * (W + 1)
    for w, v in items:
        for c in range(W, w - 1, -1):
            t = dp[c - w] + v
            if t > dp[c]:
                dp[c] = t
    return dp[W]


def val_dp(items, total_v, W):
    """DP over values: least weight that reaches every total value.

    Items are walked in ascending value order so the reachable value keeps
    growing slowly, and each item only sweeps the states its own value can
    still reach, which is much less than the whole range for small values.
    """
    inf = W + 1
    dp = [inf] * (total_v + 1)
    dp[0] = 0
    hi = 0
    for w, v in items:
        if v > total_v:
            continue
        top = hi + v
        if top > total_v:
            top = total_v
        for s in range(top, v - 1, -1):
            t = dp[s - v] + w
            if t < dp[s]:
                dp[s] = t
        hi = top
    for s in range(hi, -1, -1):
        if dp[s] <= W:
            return s
    return 0


def lp_upper(items, W):
    """Floor of the fractional-knapsack optimum, an upper bound on the answer.

    Items are ordered by value per weight with an integer key that keeps the
    order exact even when two ratios differ by less than a float can hold.
    """
    order = sorted(items, key=lambda t: (t[1] << RATIO_SHIFT) // t[0], reverse=True)
    accw = 0
    accv = 0
    for w, v in order:
        if accw + w <= W:
            accw += w
            accv += v
        else:
            return accv + ((W - accw) * v) // w
    return accv


def mitm(items, W):
    """Meet in the middle for at most 30 items.

    Each half's subset sums are packed into one int, weight << 34 | value, so
    a plain sort orders them by weight; the left half then keeps a running
    maximum of the value reachable at or under every weight, and each right
    subset is matched with a binary search for the heaviest left subset that
    still fits.
    """
    mid = len(items) >> 1
    left = [0]
    for w, v in items[:mid]:
        d = (w << SHIFT) + v
        left += [k + d for k in left]
    left.sort()
    lw = [k >> SHIFT for k in left]
    lv = [k & MASK for k in left]
    run = 0
    for i in range(len(lv)):
        b = lv[i]
        if b < run:
            lv[i] = run
        else:
            run = b
    right = [0]
    for w, v in items[mid:]:
        d = (w << SHIFT) + v
        right += [k + d for k in right]
    best = 0
    for k in right:
        i = bisect_right(lw, W - (k >> SHIFT)) - 1
        if i >= 0:
            c = (k & MASK) + lv[i]
            if c > best:
                best = c
    return best


def bnb(items, W, budget):
    """Branch and bound with a fractional-knapsack bound.

    Items are ordered by value per weight (exactly, through an integer key);
    the bound at a node is the value of a greedy fractional fill of the items
    still undecided, so a node is pruned only when no completion of it can
    beat the best answer found so far. The search is exact whenever it
    finishes within `budget` nodes; past that it gives up and returns -1 so the
    caller can fall back to an exact method.
    """
    n = len(items)
    order = sorted(range(n), key=lambda i: (items[i][1] << RATIO_SHIFT) // items[i][0], reverse=True)
    w = [0] * n
    v = [0] * n
    for j, i in enumerate(order):
        w[j] = items[i][0]
        v[j] = items[i][1]
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    sw = 0
    sv = 0
    for i in range(n):
        sw += w[i]
        sv += v[i]
        pw[i + 1] = sw
        pv[i + 1] = sv

    best = 0
    cap = W
    for i in range(n):
        if w[i] <= cap:
            cap -= w[i]
            best += v[i]

    stack = [(0, W, 0)]
    nodes = 0
    br = bisect_right
    while stack:
        i, cap, val = stack.pop()
        nodes += 1
        if nodes > budget:
            return -1
        if val > best:
            best = val
        k = br(pw, pw[i] + cap) - 1
        if k >= n:
            b = val + pv[n] - pv[i]
            if b > best:
                best = b
            continue
        b = val + pv[k] - pv[i]
        rem = cap - (pw[k] - pw[i])
        wk = w[k]
        if b * wk + rem * v[k] <= best * wk:
            continue
        if w[i] <= cap:
            stack.append((i + 1, cap, val))
            stack.append((i + 1, cap - w[i], val + v[i]))
        else:
            stack.append((i + 1, cap, val))
    return best


def prune(items, W):
    """Drop items that can never be chosen.

    At most W // w items of weight w fit together, so only the most valuable
    ones of each weight can appear in an optimal solution.
    """
    groups = {}
    for w, v in items:
        g = groups.get(w)
        if g is None:
            groups[w] = [v]
        else:
            g.append(v)
    out = []
    for w, vs in groups.items():
        k = W // w
        if len(vs) > k:
            vs.sort(reverse=True)
            del vs[k:]
        if len(vs) == 1:
            out.append((w, vs[0]))
        else:
            out.extend((w, v) for v in vs)
    return out


def solve(items, W, sumw, sumv):
    """Return the exact optimum for one case."""
    if not items:
        return 0
    if sumw <= W:
        return sumv

    k = len(items)
    if k > 600:
        items = prune(items, W)
        k = len(items)
        if not items:
            return 0
        sumw = 0
        sumv = 0
        for w, v in items:
            sumw += w
            sumv += v
        if sumw <= W:
            return sumv

    cost_cap = k * W
    cost_val = k * sumv
    cheap = cost_cap if cost_cap < cost_val else cost_val

    if k <= 3000 and cheap >= 8000:
        # Many items that share only a handful of distinct values make the
        # ratios almost tie, which starves the bound; skip the search there.
        # Values clustered near each item's weight do the same, and there the
        # capacity DP is the cheap exact answer.
        if (k <= 200 or len({v for _, v in items}) > 8) and not (k > 100 and sumv < 3 * sumw):
            budget = cheap // 30
            if budget < 1200:
                budget = 1200
            elif budget > 6000:
                budget = 6000
            r = bnb(items, W, budget)
            if r >= 0:
                return r

    if k <= 30 and (1 << ((k + 1) >> 1)) * 25 < cheap:
        return mitm(items, W)
    if cost_cap <= cost_val:
        return cap_dp(items, W)
    items.sort(key=lambda t: t[1])
    if k <= 1200:
        u = lp_upper(items, W)
        if u < sumv:
            return val_dp(items, u, W)
    return val_dp(items, sumv, W)


def main():
    local_in = sys.argv[1] if len(sys.argv) > 1 else None
    if local_in is None:
        name = os.listdir('/input')[0]
        src = '/input/' + name
    else:
        name = os.path.basename(local_in)
        src = local_in

    with open(src, 'rb') as f:
        nums = list(map(int, f.read().split()))

    out = []
    p = 1
    t = nums[0]
    for _ in range(t):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        end = p + n + n
        if n >= 2000:
            ws = nums[p:end:2]
            if max(ws) <= W:
                sw = sum(ws)
                if sw <= W:
                    out.append(sum(nums[p + 1:end:2]))
                    p = end
                    continue
        items = []
        add = items.append
        sumw = 0
        sumv = 0
        while p < end:
            w = nums[p]
            v = nums[p + 1]
            p += 2
            if w <= W and v:
                add((w, v))
                sumw += w
                sumv += v
        out.append(solve(items, W, sumw, sumv))

    path = sys.argv[2] if len(sys.argv) > 2 else '/output/' + name[:-3] + '.out'
    with open(path, 'w', newline='\n') as f:
        f.write('\n'.join(map(str, out)))
        f.write('\n')


if __name__ == '__main__':
    main()

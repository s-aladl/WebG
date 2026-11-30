// Per-client token buckets for the public game server (keyed by client IP).
// A bucket holds up to `capacity` tokens and regains `perSecond` tokens each second;
// each request takes one. Idle buckets are pruned so memory stays bounded.
export class RateLimiter {
  readonly capacity: number
  readonly perSecond: number
  readonly #now: () => number
  readonly #buckets = new Map<string, { tokens: number; at: number }>()

  constructor(capacity: number, perSecond: number, now: () => number = Date.now) {
    this.capacity = capacity; this.perSecond = perSecond; this.#now = now
  }

  /** Takes a token for `key`; false when the client must wait. */
  take(key: string): boolean {
    const now = this.#now()
    const bucket = this.#buckets.get(key) ?? { tokens: this.capacity, at: now }
    bucket.tokens = Math.min(this.capacity, bucket.tokens + (now - bucket.at) / 1000 * this.perSecond)
    bucket.at = now
    this.#buckets.set(key, bucket)
    if (bucket.tokens < 1) return false
    bucket.tokens -= 1
    return true
  }

  /** Seconds until `key` may try again (0 if it may now). */
  retryAfter(key: string): number {
    const bucket = this.#buckets.get(key)
    if (!bucket) return 0
    const tokens = Math.min(this.capacity, bucket.tokens + (this.#now() - bucket.at) / 1000 * this.perSecond)
    return tokens >= 1 ? 0 : Math.ceil((1 - tokens) / this.perSecond)
  }

  /** Forget buckets that have refilled completely. */
  prune() {
    const now = this.#now()
    for (const [key, bucket] of this.#buckets) if (bucket.tokens + (now - bucket.at) / 1000 * this.perSecond >= this.capacity) this.#buckets.delete(key)
  }

  get size() { return this.#buckets.size }
}

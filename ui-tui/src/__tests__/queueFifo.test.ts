import { describe, expect, it } from 'vitest'

import { nextSendableIndex, queueItem, type QueueItem } from '../hooks/useQueue.js'

const item = (text: string, extra: Partial<QueueItem> = {}): QueueItem => ({
  ...queueItem(text),
  ...extra
})

describe('nextSendableIndex', () => {
  it('skips an unconfirmed head and returns the next deliverable prompt', () => {
    const items = [
      item('stale redirect', { legacyAttempted: true }),
      item('later prompt')
    ]

    expect(nextSendableIndex(items)).toBe(1)
  })

  it('holds later items behind a failed item awaiting an explicit retry', () => {
    const items = [item('failed', { failed: true }), item('next')]

    expect(nextSendableIndex(items)).toBe(-1)
    expect(nextSendableIndex(items, true)).toBe(0)
  })

  it('retries the next eligible submission past an ambiguous control', () => {
    const items = [item('stale redirect', { legacyAttempted: true }), item('retryable', { failed: true })]

    expect(nextSendableIndex(items, true)).toBe(1)
  })

  it('holds later items while an earlier attempt is still in flight', () => {
    const items = [item('sending', { inFlight: true }), item('next')]

    expect(nextSendableIndex(items)).toBe(-1)
    expect(nextSendableIndex(items, true)).toBe(-1)
  })

  it('reports no deliverable item when every entry is stranded', () => {
    expect(nextSendableIndex([item('a', { legacyAttempted: true })])).toBe(-1)
  })
})

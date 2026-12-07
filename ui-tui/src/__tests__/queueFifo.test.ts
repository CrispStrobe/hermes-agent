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

  it('skips failed items until an explicit retry asks for them', () => {
    const items = [item('failed', { failed: true }), item('next')]

    expect(nextSendableIndex(items)).toBe(1)
    expect(nextSendableIndex(items, true)).toBe(0)
  })

  it('keeps an explicit retry on the head so an ambiguous control is refused there', () => {
    const items = [item('stale redirect', { legacyAttempted: true }), item('next')]

    expect(nextSendableIndex(items, true)).toBe(0)
  })

  it('skips an item already in flight', () => {
    const items = [item('sending', { inFlight: true }), item('next')]

    expect(nextSendableIndex(items)).toBe(1)
  })

  it('reports no deliverable item when every entry is stranded', () => {
    expect(nextSendableIndex([item('a', { legacyAttempted: true })])).toBe(-1)
  })
})

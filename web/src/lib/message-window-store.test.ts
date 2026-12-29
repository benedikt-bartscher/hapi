import { afterEach, describe, expect, it, vi } from 'vitest'
import { normalizeDecryptedMessage } from '@/chat/normalize'
import { reduceChatBlocks } from '@/chat/reducer'
import type { NormalizedMessage } from '@/chat/types'
import { aggregateResponseGroups } from '@/lib/assistant-runtime'
import { buildVisibleChatBlocks } from '@/chat/toolGroups'
import type { ApiClient } from '@/api/client'
import type { DecryptedMessage, MessageContextResponse, MessagesResponse } from '@/types/api'
import {
    HISTORY_WINDOW_SIZE,
    INITIAL_PAGE_SIZE,
    MAX_RETAINED_INACTIVE_WINDOWS,
    VISIBLE_WINDOW_SIZE,
    activateMessageWindow,
    appendOptimisticMessage,
    cancelOlderMessageLoad,
    clearMessageWindow,
    fetchOlderMessages,
    OLDER_LOAD_WINDOW_SIZE,
    getMessageWindowState,
    getQueuedReconcileCandidateLocalIds,
    ingestIncomingMessages,
    invalidateMessageWindow,
    fetchNewerMessages,
    loadMessageContext,
    markMessagesConsumed,
    reconcileQueuedLocalIds,
    removeCancelledMessage,
    removeOptimisticMessage,
    rewindMessageWindow,
    setMessageWindowTargetLock,
    setMessageViewMode,
    subscribeMessageWindow,
    syncTailMessages,
    recoverWindowAfterGapResume,
    recoverWindowAfterSessionSseConnect,
    updateMessageStatus,
} from '@/lib/message-window-store'

const touchedSessions = new Set<string>()

function sessionId(name: string): string {
    const id = `message-window-v2-${name}`
    touchedSessions.add(id)
    return id
}

function makeUserMessage(props: {
    id: string
    seq?: number | null
    localId?: string | null
    createdAt?: number
    invokedAt?: number | null
    status?: DecryptedMessage['status']
    scheduledAt?: number | null
}): DecryptedMessage {
    return {
        id: props.id,
        seq: props.seq ?? null,
        localId: props.localId ?? null,
        content: {
            role: 'user',
            content: { type: 'text', text: props.id }
        },
        createdAt: props.createdAt ?? 1_000,
        invokedAt: props.invokedAt,
        scheduledAt: props.scheduledAt,
        status: props.status,
        originalText: props.id
    } as DecryptedMessage
}

function makeAgentMessage(props: {
    id: string
    seq: number
    at: number
    invokedAt?: number | null
}): DecryptedMessage {
    return {
        id: props.id,
        seq: props.seq,
        localId: null,
        content: {
            role: 'agent',
            content: {
                type: 'text',
                text: props.id
            }
        },
        createdAt: props.at,
        invokedAt: props.invokedAt !== undefined ? props.invokedAt : props.at
    } as DecryptedMessage
}

function makeHiddenAgentMessage(props: { id: string; seq: number; at: number }): DecryptedMessage {
    return {
        id: props.id,
        seq: props.seq,
        localId: null,
        content: {
            role: 'agent',
            content: {
                type: 'output',
                data: { type: 'system', isMeta: true }
            }
        },
        createdAt: props.at,
        invokedAt: props.at
    } as DecryptedMessage
}

function makeReasoningMessage(id: string, streamId: string, seq: number, at: number, live = true): DecryptedMessage {
    return {
        id,
        seq,
        localId: null,
        content: {
            role: 'agent',
            content: {
                type: 'codex',
                data: { type: 'reasoning', message: id, id: streamId, ...(live ? { live: true } : {}) }
            }
        },
        createdAt: at,
        invokedAt: at
    } as DecryptedMessage
}

function makeAgentRunMessage(id: string, seq: number, at: number): DecryptedMessage {
    return {
        id,
        seq,
        localId: null,
        content: {
            role: 'agent',
            content: {
                type: 'codex',
                data: {
                    type: 'agent-run-update',
                    cardId: 'card-1',
                    agentId: 'agent-1',
                    status: 'running',
                    activity: id
                }
            }
        },
        createdAt: at,
        invokedAt: at
    } as DecryptedMessage
}

/** A row written by Claude: a step of the subagent that `parentToolUseId`
 *  started, or of the conversation. It calls a subagent, holds the result of
 *  such a call, or says its id. */
function makeClaudeMessage(props: {
    id: string
    seq: number
    parentToolUseId?: string
    startsToolUseId?: string
    resultOfToolUseId?: string | string[]
}): DecryptedMessage {
    const role = props.resultOfToolUseId ? 'user' : 'assistant'
    const content = props.resultOfToolUseId
        ? [props.resultOfToolUseId].flat().map((id) => ({ type: 'tool_result', tool_use_id: id, content: props.id }))
        : props.startsToolUseId
            ? [{ type: 'tool_use', id: props.startsToolUseId, name: 'Agent', input: { prompt: props.id } }]
            : [{ type: 'text', text: props.id }]
    return {
        id: props.id,
        seq: props.seq,
        localId: null,
        content: {
            role: 'agent',
            content: {
                type: 'output',
                data: {
                    type: role,
                    uuid: props.id,
                    parentUuid: `before-${props.id}`,
                    ...(props.parentToolUseId
                        ? { isSidechain: true, parentToolUseId: props.parentToolUseId }
                        : {}),
                    message: { role, content }
                }
            }
        },
        createdAt: props.seq * 1_000,
        invokedAt: props.seq * 1_000
    } as DecryptedMessage
}

function latestResponse(
    messages: DecryptedMessage[],
    options: {
        limit?: number
        epoch?: number
        rewriteEpoch?: number
        hasMore?: boolean
        reset?: boolean
        nextBeforeAt?: number | null
        nextBeforeSeq?: number | null
        snapshotHeadAt?: number | null
        snapshotHeadSeq?: number | null
    } = {}
): MessagesResponse {
    const newest = [...messages]
        .filter((message) => typeof message.seq === 'number')
        .sort((left, right) => (left.invokedAt ?? left.createdAt) - (right.invokedAt ?? right.createdAt))
        .at(-1)
    return {
        messages,
        page: {
            direction: 'latest',
            limit: options.limit ?? 200,
            epoch: options.epoch ?? 0,
            rewriteEpoch: options.rewriteEpoch,
            reset: options.reset ?? false,
            nextBeforeAt: options.nextBeforeAt ?? null,
            nextBeforeSeq: options.nextBeforeSeq ?? null,
            nextAfterAt: null,
            nextAfterSeq: null,
            snapshotHeadAt: options.snapshotHeadAt
                ?? (newest ? newest.invokedAt ?? newest.createdAt : null),
            snapshotHeadSeq: options.snapshotHeadSeq
                ?? (typeof newest?.seq === 'number' ? newest.seq : null),
            hasMore: options.hasMore ?? false
        }
    }
}

function afterResponse(
    messages: DecryptedMessage[],
    options: {
        epoch?: number
        rewriteEpoch?: number
        hasMore?: boolean
        nextAfterAt: number
        nextAfterSeq: number
        snapshotHeadAt: number
        snapshotHeadSeq: number
    }
): MessagesResponse {
    return {
        messages,
        page: {
            direction: 'after',
            limit: 200,
            epoch: options.epoch ?? 0,
            rewriteEpoch: options.rewriteEpoch,
            reset: false,
            nextBeforeAt: null,
            nextBeforeSeq: null,
            nextAfterAt: options.nextAfterAt,
            nextAfterSeq: options.nextAfterSeq,
            snapshotHeadAt: options.snapshotHeadAt,
            snapshotHeadSeq: options.snapshotHeadSeq,
            hasMore: options.hasMore ?? false
        }
    }
}

function beforeResponse(
    messages: DecryptedMessage[],
    options: {
        epoch?: number
        rewriteEpoch?: number
        hasMore?: boolean
        nextBeforeAt: number | null
        nextBeforeSeq: number | null
    }
): MessagesResponse {
    return {
        messages,
        page: {
            direction: 'before',
            limit: 200,
            epoch: options.epoch ?? 0,
            rewriteEpoch: options.rewriteEpoch,
            reset: false,
            nextBeforeAt: options.nextBeforeAt,
            nextBeforeSeq: options.nextBeforeSeq,
            nextAfterAt: null,
            nextAfterSeq: null,
            snapshotHeadAt: null,
            snapshotHeadSeq: null,
            hasMore: options.hasMore ?? false
        }
    }
}

function createApi(
    getMessages: ApiClient['getMessages'],
    getMessageContext: ApiClient['getMessageContext'] = async () => null
): ApiClient {
    return { getMessages, getMessageContext } as unknown as ApiClient
}

function contextResponse(
    messages: DecryptedMessage[],
    options: {
        epoch?: number
        hasMore?: boolean
        nextBeforeAt: number
        nextBeforeSeq: number
        snapshotHeadAt: number
        snapshotHeadSeq: number
        targetMessageId: string
    }
): MessageContextResponse {
    return {
        messages,
        targetMessageId: options.targetMessageId,
        page: {
            epoch: options.epoch ?? 0,
            hasMore: options.hasMore ?? false,
            nextBeforeAt: options.nextBeforeAt,
            nextBeforeSeq: options.nextBeforeSeq,
            snapshotHeadAt: options.snapshotHeadAt,
            snapshotHeadSeq: options.snapshotHeadSeq
        }
    }
}

function deferred<T>() {
    let resolve!: (value: T | PromiseLike<T>) => void
    let reject!: (reason?: unknown) => void
    const promise = new Promise<T>((resolvePromise, rejectPromise) => {
        resolve = resolvePromise
        reject = rejectPromise
    })
    return { promise, resolve, reject }
}

afterEach(() => {
    for (const id of touchedSessions) {
        setMessageWindowTargetLock(id, false)
        clearMessageWindow(id)
    }
    touchedSessions.clear()
    sessionStorage.clear()
    vi.restoreAllMocks()
})

function makeToolMessages(count: number, firstSeq: number): DecryptedMessage[] {
    return Array.from({ length: count }, (_, index) => {
        const seq = firstSeq + index
        const callId = `call-${Math.floor(index / 2)}`
        return {
            id: `tool-${seq}`,
            seq,
            localId: null,
            content: {
                role: 'agent',
                content: {
                    type: 'codex',
                    data: index % 2 === 0
                        ? { type: 'tool-call', callId, name: 'Read', input: { file_path: `/f${index}` } }
                        : { type: 'tool-call-result', callId, output: 'ok' }
                }
            },
            createdAt: seq * 1_000,
            invokedAt: seq * 1_000
        } as DecryptedMessage
    })
}

describe('message tail synchronization', () => {

    it('lets a historical target cancel and block background tail synchronization', async () => {
        const id = sessionId('target-lock')
        const response = deferred<MessagesResponse>()
        const getMessages = vi.fn(async () => await response.promise)
        const syncing = syncTailMessages(createApi(getMessages), id)

        setMessageWindowTargetLock(id, true)
        expect(getMessageWindowState(id).isSyncingTail).toBe(false)
        await syncTailMessages(createApi(vi.fn(async () => latestResponse([]))), id)
        expect(getMessages).toHaveBeenCalledTimes(1)

        response.resolve(latestResponse([
            makeAgentMessage({ id: 'stale-tail', seq: 1, at: 1_000 })
        ]))
        await syncing
        expect(getMessageWindowState(id).messages).toEqual([])

        setMessageWindowTargetLock(id, false)
    })

    it('does not reactivate a retained historical window into tail mode while locked', () => {
        const id = sessionId('target-lock-preserves-history')
        ingestIncomingMessages(id, [
            makeAgentMessage({ id: 'historical', seq: 1, at: 1_000 })
        ])
        setMessageViewMode(id, 'history')
        setMessageWindowTargetLock(id, true)

        activateMessageWindow(id)

        expect(getMessageWindowState(id).viewMode).toBe('history')
        setMessageWindowTargetLock(id, false)
    })

it('fetches one older context page before first paint when the cold page is tool-only', async () => {
        const id = sessionId('cold-tool-only-context')
        const tools = makeToolMessages(INITIAL_PAGE_SIZE, 10)
        const context = makeAgentMessage({ id: 'context', seq: 9, at: 9_000 })
        const older = deferred<MessagesResponse>()
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse(tools, {
                epoch: 1,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            }))
            .mockReturnValueOnce(older.promise)

        const syncing = syncTailMessages(createApi(getMessages), id)
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(2))
        expect(getMessages.mock.calls[1]?.[1]).toEqual({ beforeAt: 10_000, beforeSeq: 10, limit: 200 })
        expect(getMessageWindowState(id)).toMatchObject({ isSyncingTail: true, messages: [] })

        older.resolve(beforeResponse([context], {
            epoch: 1,
            hasMore: true,
            nextBeforeAt: 9_000,
            nextBeforeSeq: 9
        }))
        await syncing

        const state = getMessageWindowState(id)
        expect(state.isSyncingTail).toBe(false)
        expect(state.hasMore).toBe(true)
        expect(state.messages.map((message) => message.id)).toEqual([
            'context',
            ...tools.map((message) => message.id)
        ])
    })

    it('releases a tool-only cold page when the context page exceeds the wait budget', async () => {
        vi.useFakeTimers()
        try {
            const id = sessionId('cold-tool-only-timeout')
            const tools = makeToolMessages(INITIAL_PAGE_SIZE, 10)
            const getMessages = vi.fn()
                .mockResolvedValueOnce(latestResponse(tools, {
                    epoch: 1,
                    hasMore: true,
                    nextBeforeAt: 10_000,
                    nextBeforeSeq: 10
                }))
                .mockReturnValueOnce(new Promise(() => {}))

            const syncing = syncTailMessages(createApi(getMessages), id)
            await vi.advanceTimersByTimeAsync(500)
            await syncing

            const state = getMessageWindowState(id)
            expect(state.isSyncingTail).toBe(false)
            expect(state.messages).toHaveLength(INITIAL_PAGE_SIZE)
        } finally {
            vi.useRealTimers()
        }
    })

    it('ignores queued prompts when classifying a tool-only cold page', async () => {
        const id = sessionId('cold-tool-only-queued')
        const tools = makeToolMessages(INITIAL_PAGE_SIZE, 10)
        const queued = makeUserMessage({ id: 'queued', localId: 'queued', createdAt: 99_000, invokedAt: null })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([...tools, queued], {
                epoch: 1,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            }))
            .mockResolvedValueOnce(beforeResponse([], { epoch: 1, nextBeforeAt: null, nextBeforeSeq: null }))

        await syncTailMessages(createApi(getMessages), id)

        expect(getMessages).toHaveBeenCalledTimes(2)
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toContain('queued')
    })

    it('does not fetch context on cached re-entry with a tool-only latest page', async () => {
        const id = sessionId('reentry-tool-only')
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [makeAgentMessage({ id: 'cached', seq: 5, at: 5_000 })],
            hasMore: true,
            oldestPositionAt: 5_000,
            oldestPositionSeq: 5,
            newestPositionAt: 5_000,
            newestPositionSeq: 5,
            epoch: 1
        }))
        activateMessageWindow(id)
        const getMessages = vi.fn().mockResolvedValueOnce(latestResponse(makeToolMessages(INITIAL_PAGE_SIZE, 10), {
            epoch: 1,
            hasMore: true,
            nextBeforeAt: 10_000,
            nextBeforeSeq: 10
        }))

        await syncTailMessages(createApi(getMessages), id)

        expect(getMessages).toHaveBeenCalledTimes(1)
        expect(getMessages).toHaveBeenCalledWith(id, { limit: 20 })
    })

    it('does not fetch context when the cold page has conversation text', async () => {
        const id = sessionId('cold-text-no-context')
        const messages = [
            makeAgentMessage({ id: 'text', seq: 9, at: 9_000 }),
            ...makeToolMessages(INITIAL_PAGE_SIZE - 1, 10)
        ]
        const getMessages = vi.fn().mockResolvedValueOnce(latestResponse(messages, {
            epoch: 1,
            hasMore: true,
            nextBeforeAt: 9_000,
            nextBeforeSeq: 9
        }))

        await syncTailMessages(createApi(getMessages), id)

        expect(getMessages).toHaveBeenCalledTimes(1)
        expect(getMessageWindowState(id).messages).toHaveLength(INITIAL_PAGE_SIZE)

    })

    it('uses a small cold latest page while keeping older loads at full page size', async () => {
        const id = sessionId('cold-initial-page')
        const latestMessages = Array.from({ length: INITIAL_PAGE_SIZE }, (_, index) =>
            makeAgentMessage({
                id: `latest-${index + 1}`,
                seq: index + 1,
                at: (index + 1) * 1_000
            })
        )
        const older = makeAgentMessage({ id: 'older', seq: 0, at: 0 })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse(latestMessages, {
                epoch: 1,
                hasMore: true,
                nextBeforeAt: 1_000,
                nextBeforeSeq: 1
            }))
            .mockResolvedValueOnce(beforeResponse([older], {
                epoch: 1,
                hasMore: false,
                nextBeforeAt: 0,
                nextBeforeSeq: 0
            }))
        const api = createApi(getMessages)

        await syncTailMessages(api, id)

        expect(getMessages).toHaveBeenCalledWith(id, { limit: INITIAL_PAGE_SIZE })
        expect(getMessageWindowState(id).messages).toHaveLength(INITIAL_PAGE_SIZE)

        await fetchOlderMessages(api, id)

        expect(getMessages).toHaveBeenLastCalledWith(id, {
            beforeAt: 1_000,
            beforeSeq: 1,
            limit: 200
        })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'older',
            ...latestMessages.map((message) => message.id)
        ])
    })

    it('removes the rewound suffix immediately and applies duplicate invalidations once', async () => {
        const id = sessionId('rewind-suffix')
        const prefix = makeAgentMessage({ id: 'prefix', seq: 1, at: 1_000 })
        const target = makeUserMessage({
            id: 'target',
            seq: 2,
            localId: 'target-local-id',
            createdAt: 2_000,
            invokedAt: 2_000
        })
        const suffix = makeAgentMessage({ id: 'suffix', seq: 3, at: 3_000 })
        const getMessages = vi.fn(async () => latestResponse([prefix, target, suffix], { epoch: 1 }))

        await syncTailMessages(createApi(getMessages), id)
        rewindMessageWindow(id, 'target-local-id')
        rewindMessageWindow(id, 'target-local-id')

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['prefix'])
        expect(getMessageWindowState(id).isSyncingTail).toBe(true)
    })

    it('lets an authoritative rewind refresh through a historical target lock', async () => {
        const id = sessionId('rewind-target-lock')
        const prefix = makeAgentMessage({ id: 'prefix', seq: 1, at: 1_000 })
        const target = makeUserMessage({
            id: 'target',
            seq: 2,
            localId: 'rewind-target-lock-local-id',
            createdAt: 2_000,
            invokedAt: 2_000
        })
        const suffix = makeAgentMessage({ id: 'suffix', seq: 3, at: 3_000 })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([prefix, target, suffix], { epoch: 1 }))
            .mockResolvedValueOnce(latestResponse([prefix], { epoch: 2 }))
        const api = createApi(getMessages)

        await syncTailMessages(api, id)
        setMessageWindowTargetLock(id, true)
        rewindMessageWindow(id, 'rewind-target-lock-local-id')
        await syncTailMessages(api, id)

        expect(getMessages).toHaveBeenCalledTimes(2)
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['prefix'])
        expect(getMessageWindowState(id).isSyncingTail).toBe(false)
    })

    it('lets an epoch-change refresh through a historical target lock', async () => {
        const id = sessionId('epoch-target-lock')
        const current = makeAgentMessage({ id: 'current', seq: 10, at: 10_000 })
        const fresh = makeAgentMessage({ id: 'fresh', seq: 20, at: 20_000 })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([current], {
                epoch: 1,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            }))
            .mockResolvedValueOnce(beforeResponse([], {
                epoch: 2,
                hasMore: false,
                nextBeforeAt: null,
                nextBeforeSeq: null
            }))
            .mockResolvedValueOnce(latestResponse([fresh], { epoch: 2 }))
        const api = createApi(getMessages)

        await syncTailMessages(api, id)
        setMessageWindowTargetLock(id, true)
        await fetchOlderMessages(api, id)

        expect(getMessages).toHaveBeenCalledTimes(3)
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['fresh'])
        expect(getMessageWindowState(id).isSyncingTail).toBe(false)
    })

    it('clears the window when the rewind boundary is outside the loaded page', async () => {
        const id = sessionId('rewind-boundary-not-loaded')
        const current = makeAgentMessage({ id: 'current', seq: 40, at: 40_000 })
        const getMessages = vi.fn(async () => latestResponse([current], { epoch: 1 }))

        await syncTailMessages(createApi(getMessages), id)
        rewindMessageWindow(id, 'boundary-not-loaded')

        expect(getMessageWindowState(id).messages).toEqual([])
    })

    it('deduplicates delayed rewind events across consecutive boundaries', async () => {
        const id = sessionId('rewind-delayed-event')
        const prefix = makeAgentMessage({ id: 'prefix', seq: 1, at: 1_000 })
        const firstBoundary = makeUserMessage({
            id: 'first-boundary',
            seq: 2,
            localId: 'first-boundary-local-id',
            createdAt: 2_000,
            invokedAt: 2_000
        })
        const secondBoundary = makeUserMessage({
            id: 'second-boundary',
            seq: 3,
            localId: 'second-boundary-local-id',
            createdAt: 3_000,
            invokedAt: 3_000
        })
        const suffix = makeAgentMessage({ id: 'suffix', seq: 4, at: 4_000 })
        const getMessages = vi.fn(async () => latestResponse(
            [prefix, firstBoundary, secondBoundary, suffix],
            { epoch: 1 }
        ))

        await syncTailMessages(createApi(getMessages), id)
        rewindMessageWindow(id, 'second-boundary-local-id')
        rewindMessageWindow(id, 'first-boundary-local-id')
        rewindMessageWindow(id, 'second-boundary-local-id')

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['prefix'])
    })

    it('retains the current window while a latest reset is in flight', async () => {
        const id = sessionId('invalidation-preserves-window')
        const current = makeAgentMessage({ id: 'current', seq: 10, at: 10_000 })
        const latest = makeAgentMessage({ id: 'latest', seq: 20, at: 20_000 })
        const response = deferred<MessagesResponse>()
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([current], { epoch: 1 }))
            .mockImplementationOnce(async () => await response.promise)
        const api = createApi(getMessages)

        await syncTailMessages(api, id)
        invalidateMessageWindow(id)

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['current'])
        expect(getMessageWindowState(id).isSyncingTail).toBe(true)

        const syncing = syncTailMessages(api, id)
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(2))
        expect(getMessages.mock.calls[1]?.[1]).toEqual({ limit: 200 })

        response.resolve(latestResponse([latest], { epoch: 2 }))
        await syncing

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['latest'])
        expect(getMessageWindowState(id).isSyncingTail).toBe(false)
    })

    it('renders a persisted window immediately, then requests a small latest tail on re-entry', async () => {
        const id = sessionId('reentry')
        const cached = makeAgentMessage({ id: 'cached', seq: 40, at: 40_000 })
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [cached],
            hasMore: true,
            oldestPositionAt: 40_000,
            oldestPositionSeq: 40,
            newestPositionAt: 40_000,
            newestPositionSeq: 40,
            epoch: 3,
            requiresLatestReset: false
        }))

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['cached'])
        setMessageViewMode(id, 'history')
        activateMessageWindow(id)
        expect(getMessageWindowState(id).viewMode).toBe('tail')

        const response = deferred<MessagesResponse>()
        const getMessages = vi.fn(async () => await response.promise)
        const syncing = syncTailMessages(createApi(getMessages), id)

        expect(getMessages).toHaveBeenCalledWith(id, { limit: INITIAL_PAGE_SIZE })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['cached'])
        expect(getMessageWindowState(id).isSyncingTail).toBe(true)
        // Cached re-entry exposes the in-flight catch-up window so the view
        // can render a "fetching latest messages" affordance over the stale
        // rows instead of silently swapping them for fresh ones.
        expect(getMessageWindowState(id).preferLatestOnActivation).toBe(true)

        const latest = makeAgentMessage({ id: 'latest', seq: 2_040, at: 2_040_000 })
        response.resolve(latestResponse([latest], {
            limit: 20,
            epoch: 3,
            hasMore: true,
            nextBeforeAt: 1_841_000,
            nextBeforeSeq: 1_841
        }))
        await syncing

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['latest'])
        expect(getMessageWindowState(id).hasMore).toBe(true)
        expect('pending' in getMessageWindowState(id)).toBe(false)
        // The catch-up window closes once the authoritative tail lands.
        expect(getMessageWindowState(id).preferLatestOnActivation).toBe(false)
    })

    it('keeps the catch-up flag across a failed re-entry sync and clears it once a retry lands', async () => {
        const id = sessionId('reentry-failure')
        const cached = makeAgentMessage({ id: 'cached', seq: 40, at: 40_000 })
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [cached],
            hasMore: true,
            oldestPositionAt: 40_000,
            oldestPositionSeq: 40,
            newestPositionAt: 40_000,
            newestPositionSeq: 40,
            epoch: 3,
            requiresLatestReset: false
        }))
        setMessageViewMode(id, 'history')
        activateMessageWindow(id)
        expect(getMessageWindowState(id).preferLatestOnActivation).toBe(true)

        await syncTailMessages(createApi(vi.fn(async () => {
            throw new Error('offline')
        })), id)
        // The failed tail sync settles (no endless spinner state), surfaces a
        // warning, and deliberately retains the catch-up flag so the next
        // sync still prefers the authoritative latest page over the stale
        // cache.
        expect(getMessageWindowState(id).isSyncingTail).toBe(false)
        expect(getMessageWindowState(id).preferLatestOnActivation).toBe(true)
        expect(getMessageWindowState(id).warning).toBeTruthy()

        const latest = makeAgentMessage({ id: 'latest', seq: 2_040, at: 2_040_000 })
        await syncTailMessages(createApi(vi.fn(async () => await latestResponse([latest], {
            limit: 20,
            epoch: 3,
            hasMore: true,
            nextBeforeAt: 1_841_000,
            nextBeforeSeq: 1_841
        }))), id)
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['latest'])
        expect(getMessageWindowState(id).preferLatestOnActivation).toBe(false)
        expect(getMessageWindowState(id).isSyncingTail).toBe(false)
    })

    it('retains Codex round duration through persisted re-entry and a user-free latest tail', async () => {
        const id = sessionId('codex-round-duration')
        const tail: DecryptedMessage[] = [
            { type: 'message', message: 'completed answer' },
            { type: 'token_count', flavor: 'codex', model: 'gpt-5.4',
                info: { last_token_usage: { input_tokens: 100, output_tokens: 10 } } },
            { type: 'turn_duration', flavor: 'codex', durationMs: 39_426 }
        ].map((data, index) => ({ id: `round-${index}`, seq: 40 + index, localId: null,
            createdAt: 40_000 + index, content: { role: 'agent', content: { type: 'codex', data: { ...data, turn_id: 'round' } } } }))
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: tail, hasMore: true, oldestPositionAt: 40_000, oldestPositionSeq: 40,
            newestPositionAt: 40_002, newestPositionSeq: 42, epoch: 3
        }))
        const assertDuration = () => {
            const messages = getMessageWindowState(id).messages
            expect(messages.map(message => message.id)).toEqual(['round-0', 'round-1', 'round-2'])
            const normalized = messages.map(normalizeDecryptedMessage).filter((message): message is NormalizedMessage => message !== null)
            const { blocks } = reduceChatBlocks(normalized, null)
            const visible = buildVisibleChatBlocks(blocks, { hasMoreMessages: true })
            expect(aggregateResponseGroups(visible).get('round-0:0')?.roundSummary).toMatchObject({
                durationMs: 39_426, numTurns: 1, usage: { input_tokens: 100, output_tokens: 10 }
            })
        }
        assertDuration()
        activateMessageWindow(id)
        const getMessages = vi.fn(async () => latestResponse(JSON.parse(JSON.stringify(tail)) as DecryptedMessage[], {
            epoch: 3, limit: 20, hasMore: true, nextBeforeAt: 40_000, nextBeforeSeq: 40
        }))
        await syncTailMessages(createApi(getMessages), id)
        expect(getMessages).toHaveBeenCalledWith(id, { limit: 20 })
        assertDuration()
    })

    it('preserves queued rows while replacing stale server rows on re-entry', async () => {
        const id = sessionId('reentry-queued')
        const cached = makeAgentMessage({ id: 'cached', seq: 40, at: 4_000 })
        const queued = makeUserMessage({
            id: 'local-1',
            localId: 'local-1',
            createdAt: 4_100,
            invokedAt: null,
            status: 'queued'
        })
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [cached, queued],
            hasMore: true,
            oldestPositionAt: 4_000,
            oldestPositionSeq: 40,
            newestPositionAt: 4_000,
            newestPositionSeq: 40,
            epoch: 3
        }))

        activateMessageWindow(id)
        const latest = makeAgentMessage({ id: 'latest', seq: 2_000, at: 200_000 })
        const getMessages = vi.fn(async () => latestResponse([latest], { epoch: 3 }))
        await syncTailMessages(createApi(getMessages), id)

        expect(getMessages).toHaveBeenCalledWith(id, { limit: 20 })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'local-1',
            'latest'
        ])
        expect(getMessageWindowState(id).messages).toContainEqual(expect.objectContaining({
            id: 'local-1',
            status: 'queued'
        }))
    })

    it('keeps the latest page cursor available for older history after re-entry', async () => {
        const id = sessionId('reentry-older-history')
        const cached = makeAgentMessage({ id: 'cached', seq: 40, at: 40_000 })
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [cached],
            hasMore: true,
            oldestPositionAt: 40_000,
            oldestPositionSeq: 40,
            newestPositionAt: 40_000,
            newestPositionSeq: 40,
            epoch: 3
        }))

        activateMessageWindow(id)
        const latest = [
            makeAgentMessage({ id: 'latest-1', seq: 2_039, at: 2_039_000 }),
            makeAgentMessage({ id: 'latest-2', seq: 2_040, at: 2_040_000 })
        ]
        const older = makeAgentMessage({ id: 'older', seq: 2_038, at: 2_038_000 })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse(latest, {
                limit: INITIAL_PAGE_SIZE,
                epoch: 3,
                hasMore: true,
                nextBeforeAt: 2_039_000,
                nextBeforeSeq: 2_039
            }))
            .mockResolvedValueOnce(beforeResponse([older], {
                epoch: 3,
                hasMore: false,
                nextBeforeAt: 2_038_000,
                nextBeforeSeq: 2_038
            }))
        const api = createApi(getMessages)

        await syncTailMessages(api, id)
        await fetchOlderMessages(api, id)

        expect(getMessages.mock.calls[0]?.[1]).toEqual({ limit: INITIAL_PAGE_SIZE })
        expect(getMessages.mock.calls[1]?.[1]).toEqual({
            beforeAt: 2_039_000,
            beforeSeq: 2_039,
            limit: 200
        })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'older',
            'latest-1',
            'latest-2'
        ])
    })

    it('keeps cached messages visible when the re-entry refresh fails', async () => {
        const id = sessionId('reentry-refresh-failure')
        const cached = makeAgentMessage({ id: 'cached', seq: 40, at: 40_000 })
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [cached],
            hasMore: true,
            oldestPositionAt: 40_000,
            oldestPositionSeq: 40,
            newestPositionAt: 40_000,
            newestPositionSeq: 40,
            epoch: 3
        }))

        activateMessageWindow(id)
        const getMessages = vi.fn(async () => {
            throw new Error('latest tail unavailable')
        })

        await syncTailMessages(createApi(getMessages), id)

        expect(getMessages).toHaveBeenCalledWith(id, { limit: INITIAL_PAGE_SIZE })
        expect(getMessageWindowState(id)).toMatchObject({
            messages: [cached],
            isSyncingTail: false,
            warning: 'latest tail unavailable'
        })
    })

    it('preserves live and optimistic rows that arrive during a re-entry refresh', async () => {
        const id = sessionId('reentry-concurrent-rows')
        const cached = makeAgentMessage({ id: 'cached', seq: 40, at: 40_000 })
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [cached],
            hasMore: true,
            oldestPositionAt: 40_000,
            oldestPositionSeq: 40,
            newestPositionAt: 40_000,
            newestPositionSeq: 40,
            epoch: 3
        }))

        activateMessageWindow(id)
        const response = deferred<MessagesResponse>()
        const getMessages = vi.fn(async () => await response.promise)
        const syncing = syncTailMessages(createApi(getMessages), id)
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledWith(id, { limit: INITIAL_PAGE_SIZE }))

        const optimistic = makeUserMessage({
            id: 'local-1',
            localId: 'local-1',
            createdAt: 41_000,
            invokedAt: null,
            status: 'sending'
        })
        appendOptimisticMessage(id, optimistic)
        const live = makeAgentMessage({ id: 'live', seq: 41, at: 41_000 })
        ingestIncomingMessages(id, [live])

        response.resolve(latestResponse([
            makeAgentMessage({ id: 'latest', seq: 2_040, at: 2_040_000 })
        ], { limit: INITIAL_PAGE_SIZE, epoch: 3 }))
        await syncing

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'live',
            'local-1',
            'latest'
        ])
    })

    it('keeps incremental synchronization for non-activation refreshes', async () => {
        const id = sessionId('incremental-refresh')
        const cached = makeAgentMessage({ id: 'cached', seq: 40, at: 40_000 })
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [cached],
            hasMore: true,
            oldestPositionAt: 40_000,
            oldestPositionSeq: 40,
            newestPositionAt: 40_000,
            newestPositionSeq: 40,
            epoch: 3,
            requiresLatestReset: false
        }))

        const latest = makeAgentMessage({ id: 'latest', seq: 41, at: 41_000 })
        const getMessages = vi.fn(async () => afterResponse([latest], {
            epoch: 3,
            nextAfterAt: 41_000,
            nextAfterSeq: 41,
            snapshotHeadAt: 41_000,
            snapshotHeadSeq: 41
        }))
        await syncTailMessages(createApi(getMessages), id)

        expect(getMessages).toHaveBeenCalledWith(id, {
            afterAt: 40_000,
            afterSeq: 40,
            untilAt: null,
            untilSeq: null,
            epoch: 3,
            limit: 200
        })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'cached',
            'latest'
        ])
    })

    it('preserves SSE rows that arrive while the latest snapshot is in flight', async () => {
        const id = sessionId('latest-sse-race')
        const response = deferred<MessagesResponse>()
        const getMessages = vi.fn(async () => await response.promise)
        const syncing = syncTailMessages(createApi(getMessages), id)

        ingestIncomingMessages(id, [
            makeAgentMessage({ id: 'concurrent', seq: 2, at: 2_000 })
        ])
        response.resolve(latestResponse([
            makeAgentMessage({ id: 'snapshot', seq: 1, at: 1_000 })
        ], { epoch: 1 }))
        await syncing

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'snapshot',
            'concurrent'
        ])
        expect(getMessageWindowState(id).newestSeq).toBe(2)
    })

    it('reconciles an optimistic send echoed by an in-flight latest response', async () => {
        const id = sessionId('latest-optimistic-echo')
        const response = deferred<MessagesResponse>()
        const syncing = syncTailMessages(createApi(vi.fn(async () => await response.promise)), id)
        appendOptimisticMessage(id, makeUserMessage({
            id: 'local-1',
            localId: 'local-1',
            createdAt: 1_000,
            invokedAt: null,
            status: 'sending'
        }))

        response.resolve(latestResponse([
            makeUserMessage({
                id: 'server-1',
                seq: 1,
                localId: 'local-1',
                createdAt: 1_000,
                invokedAt: null
            })
        ], { epoch: 1 }))
        await syncing

        expect(getMessageWindowState(id).messages).toEqual([
            expect.objectContaining({
                id: 'server-1',
                localId: 'local-1',
                status: 'sending'
            })
        ])
    })

    it('uses the oldest retained row after a latest and SSE merge trims the window', async () => {
        const id = sessionId('latest-sse-trim-cursor')
        const response = deferred<MessagesResponse>()
        const getMessages = vi.fn()
            .mockImplementationOnce(async () => await response.promise)
            .mockResolvedValueOnce(beforeResponse([], {
                epoch: 1,
                hasMore: false,
                nextBeforeAt: null,
                nextBeforeSeq: null
            }))
        const api = createApi(getMessages)
        const syncing = syncTailMessages(api, id)

        ingestIncomingMessages(id, Array.from({ length: 450 }, (_, index) => {
            const seq = index + 201
            return makeAgentMessage({ id: `concurrent-${seq}`, seq, at: seq })
        }))
        response.resolve(latestResponse(
            Array.from({ length: 200 }, (_, index) => {
                const seq = index + 1
                return makeAgentMessage({ id: `snapshot-${seq}`, seq, at: seq })
            }),
            {
                epoch: 1,
                hasMore: false,
                nextBeforeAt: 1,
                nextBeforeSeq: 1
            }
        ))
        await syncing

        await fetchOlderMessages(api, id)

        expect(getMessages.mock.calls[1]?.[1]).toEqual({
            beforeAt: 251,
            beforeSeq: 251,
            limit: 200
        })
    })

    it('commits each forward page before the next page resolves', async () => {
        const id = sessionId('page-commit')
        const initial = makeAgentMessage({ id: 'initial', seq: 1, at: 1_000 })
        const firstDelta = makeAgentMessage({ id: 'delta-1', seq: 2, at: 2_000 })
        const secondDelta = makeAgentMessage({ id: 'delta-2', seq: 3, at: 3_000 })
        const secondPage = deferred<MessagesResponse>()
        let call = 0
        const getMessages = vi.fn(async () => {
            call += 1
            if (call === 1) return latestResponse([initial], { epoch: 1 })
            if (call === 2) {
                return afterResponse([firstDelta], {
                    epoch: 1,
                    nextAfterAt: 2_000,
                    nextAfterSeq: 2,
                    snapshotHeadAt: 3_000,
                    snapshotHeadSeq: 3,
                    hasMore: true
                })
            }
            return await secondPage.promise
        })
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        const syncing = syncTailMessages(api, id)
        await vi.waitFor(() => {
            expect(getMessageWindowState(id).messages.map((message) => message.id)).toContain('delta-1')
            expect(getMessages).toHaveBeenCalledTimes(3)
        })
        expect(getMessageWindowState(id).isSyncingTail).toBe(true)

        secondPage.resolve(afterResponse([secondDelta], {
            epoch: 1,
            nextAfterAt: 3_000,
            nextAfterSeq: 3,
            snapshotHeadAt: 3_000,
            snapshotHeadSeq: 3
        }))
        await syncing

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'initial',
            'delta-1',
            'delta-2'
        ])
    })

    it('keeps the newest SSE cursor when a forward page finishes behind it', async () => {
        const id = sessionId('forward-sse-cursor')
        const initial = makeAgentMessage({ id: 'initial', seq: 10, at: 1_000 })
        const stalePage = deferred<MessagesResponse>()
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([initial], { epoch: 5 }))
            .mockImplementationOnce(async () => await stalePage.promise)
            .mockResolvedValueOnce(afterResponse([], {
                epoch: 5,
                nextAfterAt: 1_200,
                nextAfterSeq: 12,
                snapshotHeadAt: 1_200,
                snapshotHeadSeq: 12
            }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        const syncing = syncTailMessages(api, id)
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(2))
        ingestIncomingMessages(id, [
            makeAgentMessage({ id: 'concurrent', seq: 12, at: 1_200 })
        ])
        stalePage.resolve(afterResponse([
            makeAgentMessage({ id: 'page', seq: 11, at: 1_100 })
        ], {
            epoch: 5,
            nextAfterAt: 1_100,
            nextAfterSeq: 11,
            snapshotHeadAt: 1_100,
            snapshotHeadSeq: 11
        }))
        await syncing

        await syncTailMessages(api, id)

        expect(getMessages.mock.calls[2]?.[1]).toEqual({
            afterAt: 1_200,
            afterSeq: 12,
            untilAt: null,
            untilSeq: null,
            epoch: 5,
            limit: 200
        })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'initial',
            'page',
            'concurrent'
        ])
    })

    it('invalidates an in-flight incremental request when re-entry prioritizes latest', async () => {
        const id = sessionId('reentry-in-flight')
        const cached = makeAgentMessage({ id: 'cached', seq: 40, at: 40_000 })
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [cached],
            hasMore: true,
            oldestPositionAt: 40_000,
            oldestPositionSeq: 40,
            newestPositionAt: 40_000,
            newestPositionSeq: 40,
            epoch: 3,
            requiresLatestReset: false
        }))

        const staleResponse = deferred<MessagesResponse>()
        const latest = makeAgentMessage({ id: 'latest', seq: 2_040, at: 2_040_000 })
        const getMessages = vi.fn()
            .mockImplementationOnce(async () => await staleResponse.promise)
            .mockResolvedValueOnce(latestResponse([latest], { epoch: 3 }))
        const api = createApi(getMessages)
        const initialSync = syncTailMessages(api, id)
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(1))

        activateMessageWindow(id)
        const reentrySync = syncTailMessages(api, id)
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(2))
        expect(getMessages.mock.calls[1]?.[1]).toEqual({ limit: 20 })
        staleResponse.resolve(afterResponse([
            makeAgentMessage({ id: 'stale-page', seq: 41, at: 41_000 })
        ], {
            epoch: 3,
            nextAfterAt: 41_000,
            nextAfterSeq: 41,
            snapshotHeadAt: 2_040_000,
            snapshotHeadSeq: 2_040,
            hasMore: true
        }))

        await initialSync
        await reentrySync

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['latest'])
    })

    it('deduplicates SSE and REST delivery while preserving the authoritative invocation timestamp', async () => {
        const id = sessionId('dedupe')
        const initial = makeAgentMessage({ id: 'initial', seq: 1, at: 1_000 })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([initial], { epoch: 2 }))
            .mockResolvedValueOnce(afterResponse([
                makeAgentMessage({ id: 'same', seq: 2, at: 1_500, invokedAt: null })
            ], {
                epoch: 2,
                nextAfterAt: 2_000,
                nextAfterSeq: 2,
                snapshotHeadAt: 2_000,
                snapshotHeadSeq: 2
            }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        ingestIncomingMessages(id, [makeAgentMessage({ id: 'same', seq: 2, at: 1_500, invokedAt: 2_000 })])
        await syncTailMessages(api, id)

        const matches = getMessageWindowState(id).messages.filter((message) => message.id === 'same')
        expect(matches).toHaveLength(1)
        expect(matches[0]?.invokedAt).toBe(2_000)
    })

    it('does not advance the tail cursor from an out-of-band consumed update', async () => {
        const id = sessionId('consumed-cursor-gap')
        const queued = makeUserMessage({
            id: 'queued',
            seq: 1,
            localId: 'local-1',
            createdAt: 1_000,
            invokedAt: null,
            status: 'queued'
        })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([queued], { epoch: 1 }))
            .mockResolvedValueOnce(afterResponse([
                makeAgentMessage({ id: 'missed', seq: 2, at: 2_000 })
            ], {
                epoch: 1,
                nextAfterAt: 3_000,
                nextAfterSeq: 1,
                snapshotHeadAt: 3_000,
                snapshotHeadSeq: 1
            }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        markMessagesConsumed(id, ['local-1'], 3_000)
        await syncTailMessages(api, id)

        expect(getMessages.mock.calls[1]?.[1]).toEqual({
            afterAt: 1_000,
            afterSeq: 1,
            untilAt: null,
            untilSeq: null,
            epoch: 1,
            limit: 200
        })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'missed',
            'queued'
        ])
    })

    it('runs a guaranteed trailing request after an in-flight synchronization', async () => {
        const id = sessionId('trailing')
        const firstRequest = deferred<MessagesResponse>()
        const secondRequest = deferred<MessagesResponse>()
        const getMessages = vi.fn()
            .mockImplementationOnce(async () => await firstRequest.promise)
            .mockImplementationOnce(async () => await secondRequest.promise)
        const api = createApi(getMessages)

        const first = syncTailMessages(api, id)
        const trailing = syncTailMessages(api, id, { ensureAfterCurrent: true })
        expect(getMessages).toHaveBeenCalledTimes(1)

        firstRequest.resolve(latestResponse([
            makeAgentMessage({ id: 'first', seq: 1, at: 1_000 })
        ], { epoch: 1 }))
        await first
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(2))

        let trailingResolved = false
        void trailing.then(() => {
            trailingResolved = true
        })
        await Promise.resolve()
        expect(trailingResolved).toBe(false)

        secondRequest.resolve(afterResponse([], {
            epoch: 1,
            nextAfterAt: 1_000,
            nextAfterSeq: 1,
            snapshotHeadAt: 1_000,
            snapshotHeadSeq: 1
        }))
        await trailing
        expect(trailingResolved).toBe(true)
    })

    it('replaces stale server rows on epoch reset and preserves a not-yet-echoed optimistic send', async () => {
        const id = sessionId('epoch-reset')
        const old = makeAgentMessage({ id: 'old', seq: 1, at: 1_000 })
        const fresh = makeAgentMessage({ id: 'fresh', seq: 2, at: 2_000 })
        const optimistic = makeUserMessage({
            id: 'local-1',
            localId: 'local-1',
            createdAt: 1_500,
            invokedAt: null,
            status: 'sending'
        })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([old], { epoch: 1 }))
            .mockResolvedValueOnce(latestResponse([fresh], { epoch: 2, reset: true }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)
        appendOptimisticMessage(id, optimistic)

        await syncTailMessages(api, id)

        const state = getMessageWindowState(id)
        expect(state.messages.map((message) => message.id)).toEqual(['local-1', 'fresh'])
        expect(state.epoch).toBe(2)
    })

    it('preserves concurrent SSE and optimistic rows while applying an epoch reset', async () => {
        const id = sessionId('epoch-reset-sse-race')
        const old = makeAgentMessage({ id: 'old', seq: 1, at: 1_000 })
        const reset = deferred<MessagesResponse>()
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([old], { epoch: 1 }))
            .mockImplementationOnce(async () => await reset.promise)
        const api = createApi(getMessages)
        await syncTailMessages(api, id)
        appendOptimisticMessage(id, makeUserMessage({
            id: 'local-reset',
            localId: 'local-reset',
            createdAt: 1_500,
            invokedAt: null,
            status: 'sending'
        }))

        const syncing = syncTailMessages(api, id)
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(2))
        ingestIncomingMessages(id, [
            makeAgentMessage({ id: 'concurrent', seq: 3, at: 3_000 })
        ])
        reset.resolve(latestResponse([
            makeAgentMessage({ id: 'fresh', seq: 2, at: 2_000 })
        ], { epoch: 2, reset: true }))
        await syncing

        const state = getMessageWindowState(id)
        expect(state.messages.map((message) => message.id)).toEqual([
            'local-reset',
            'fresh',
            'concurrent'
        ])
        expect(state.epoch).toBe(2)
        expect(state.newestSeq).toBe(3)
    })

    it('removes earlier HTTP pages when the epoch resets later in the same catch-up', async () => {
        const id = sessionId('mid-catch-up-reset')
        const reset = deferred<MessagesResponse>()
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([
                makeAgentMessage({ id: 'initial', seq: 1, at: 1_000 })
            ], { epoch: 1 }))
            .mockResolvedValueOnce(afterResponse([
                makeAgentMessage({ id: 'stale-page', seq: 2, at: 2_000 })
            ], {
                epoch: 1,
                nextAfterAt: 2_000,
                nextAfterSeq: 2,
                snapshotHeadAt: 3_000,
                snapshotHeadSeq: 3,
                hasMore: true
            }))
            .mockImplementationOnce(async () => await reset.promise)
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        const syncing = syncTailMessages(api, id)
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(3))
        ingestIncomingMessages(id, [
            makeAgentMessage({ id: 'concurrent', seq: 11, at: 11_000 })
        ])
        reset.resolve(latestResponse([
            makeAgentMessage({ id: 'fresh', seq: 10, at: 10_000 })
        ], { epoch: 2, reset: true }))
        await syncing

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'fresh',
            'concurrent'
        ])
        expect(getMessageWindowState(id).epoch).toBe(2)
    })

    it('invalidates an old request when the window is cleared and reloaded', async () => {
        const id = sessionId('clear-generation')
        const stale = deferred<MessagesResponse>()
        const getMessages = vi.fn()
            .mockImplementationOnce(async () => await stale.promise)
            .mockResolvedValueOnce(latestResponse([
                makeAgentMessage({ id: 'fresh', seq: 2, at: 2_000 })
            ], { epoch: 0 }))
        const api = createApi(getMessages)

        const oldSync = syncTailMessages(api, id)
        clearMessageWindow(id)
        await syncTailMessages(api, id)
        stale.reject(new Error('stale failure'))
        await oldSync

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['fresh'])
        expect(getMessageWindowState(id).warning).toBeNull()
    })

    it('releases a historical target lock when the window is cleared', async () => {
        const id = sessionId('clear-target-lock')
        const getMessages = vi.fn(async () => latestResponse([
            makeAgentMessage({ id: 'fresh-after-clear', seq: 1, at: 1_000 })
        ]))
        const api = createApi(getMessages)

        setMessageWindowTargetLock(id, true)
        clearMessageWindow(id)
        await syncTailMessages(api, id)

        expect(getMessages).toHaveBeenCalledTimes(1)
        expect(getMessageWindowState(id).messages.map((message) => message.id))
            .toEqual(['fresh-after-clear'])
    })

    it('does not backfill older pages during the latest-tail request', async () => {
        const id = sessionId('no-cold-backfill')
        const traceRows = Array.from({ length: 200 }, (_, index) =>
            makeAgentRunMessage(`trace-${index}`, index + 101, index + 10_000)
        )
        const getMessages = vi.fn(async () => latestResponse(traceRows, {
            epoch: 0,
            hasMore: true,
            nextBeforeAt: 10_000,
            nextBeforeSeq: 101
        }))

        await syncTailMessages(createApi(getMessages), id)

        expect(getMessages).toHaveBeenCalledTimes(1)
        expect(getMessages).toHaveBeenCalledWith(id, { limit: INITIAL_PAGE_SIZE })
        expect(getMessageWindowState(id).hasMore).toBe(true)
    })
})

describe('live rows older than the latest page', () => {
    function rows(from: number, to: number): DecryptedMessage[] {
        return Array.from({ length: to - from + 1 }, (_, index) => (
            makeAgentMessage({ id: `row-${from + index}`, seq: from + index, at: from + index })
        ))
    }

    function rowIds(from: number, to: number): string[] {
        return rows(from, to).map((message) => message.id)
    }

    function latestRows(from: number, to: number): MessagesResponse {
        return latestResponse(rows(from, to), { hasMore: true, nextBeforeAt: from, nextBeforeSeq: from })
    }

    function loadedIds(id: string): string[] {
        return getMessageWindowState(id).messages.map((message) => message.id)
    }

    /** Rows 101 to 700 fill the window, so the next live row is trimmed and marks it for a reset. */
    function readFarBack(id: string): void {
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: rows(101, 700),
            hasMore: true,
            oldestPositionAt: 101,
            oldestPositionSeq: 101,
            newestPositionAt: 700,
            newestPositionSeq: 700,
            epoch: 0,
            requiresLatestReset: false
        }))
        setMessageViewMode(id, 'history')
    }

    it('leaves them out on the return to the end, so older paging also loads the rows missing after them', async () => {
        const id = sessionId('live-rows-before-reset-page')
        const resetPage = deferred<MessagesResponse>()
        const getMessages = vi.fn()
            .mockImplementationOnce(async () => await resetPage.promise)
            .mockResolvedValueOnce(beforeResponse(rows(541, 740), { nextBeforeAt: 541, nextBeforeSeq: 541 }))
        const api = createApi(getMessages)
        readFarBack(id)
        ingestIncomingMessages(id, rows(701, 701))

        setMessageViewMode(id, 'tail')
        const syncing = syncTailMessages(api, id)
        ingestIncomingMessages(id, rows(702, 706))
        // The connection breaks here, so rows 707 to 740 never arrive live.
        resetPage.resolve(latestRows(741, 940))
        await syncing
        expect(loadedIds(id)).toEqual(rowIds(741, 940))

        // Enough live rows to trim some of rows 702 to 706, had they stayed.
        ingestIncomingMessages(id, rows(941, 1_138))
        await fetchOlderMessages(api, id)

        expect(getMessages.mock.calls[1]?.[1]).toMatchObject({ beforeAt: 741, beforeSeq: 741 })
        expect(loadedIds(id)).toEqual(rowIds(541, 1_138))
    })

    it('leaves them out when the first page only arrives after a reconnect, but keeps unsent and queued prompts', async () => {
        const id = sessionId('live-rows-before-first-page')
        const queued = makeUserMessage({ id: 'queued', seq: 3, localId: 'local-3', createdAt: 3, invokedAt: null })
        const unsent = makeUserMessage({ id: 'unsent', localId: 'unsent', createdAt: 4, invokedAt: null, status: 'failed' })
        const getMessages = vi.fn()
            .mockRejectedValueOnce(new Error('offline'))
            .mockResolvedValueOnce(latestRows(81, 100))
        const api = createApi(getMessages)

        const opening = syncTailMessages(api, id)
        ingestIncomingMessages(id, [...rows(1, 2), queued])
        appendOptimisticMessage(id, unsent)
        await opening
        await recoverWindowAfterGapResume(api, id)

        expect(loadedIds(id)).toEqual(['queued', 'unsent', ...rowIds(81, 100)])
    })

    it('leaves them out when some were trimmed before the first page', async () => {
        const id = sessionId('trimmed-live-rows-before-first-page')
        const firstPage = deferred<MessagesResponse>()
        const getMessages = vi.fn()
            .mockImplementationOnce(async () => await firstPage.promise)
            .mockResolvedValueOnce(beforeResponse(rows(401, 600), { nextBeforeAt: 401, nextBeforeSeq: 401 }))
        const api = createApi(getMessages)
        const opening = syncTailMessages(api, id)
        ingestIncomingMessages(id, rows(1, VISIBLE_WINDOW_SIZE + 1))
        firstPage.resolve(latestRows(601, 620))
        await opening
        expect(loadedIds(id)).toEqual(rowIds(601, 620))

        await fetchOlderMessages(api, id)

        expect(getMessages.mock.calls[1]?.[1]).toMatchObject({ beforeAt: 601, beforeSeq: 601 })
    })

    it('keeps them when the page has nothing older, because older paging would never load them', async () => {
        const id = sessionId('live-row-before-the-only-page')
        const page = deferred<MessagesResponse>()
        const opening = syncTailMessages(createApi(async () => await page.promise), id)
        ingestIncomingMessages(id, rows(1, 1))
        page.resolve(latestResponse(rows(2, 3), { nextBeforeAt: 2, nextBeforeSeq: 2 }))
        await opening

        expect(loadedIds(id)).toEqual(rowIds(1, 3))
    })

    it('keeps all rows of a chat that was opened while it was empty', async () => {
        const id = sessionId('live-rows-since-the-start')
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([]))
            .mockResolvedValueOnce(afterResponse([], {
                nextAfterAt: 250,
                nextAfterSeq: 250,
                snapshotHeadAt: 250,
                snapshotHeadSeq: 250
            }))
            .mockResolvedValueOnce(latestRows(51, 250))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)
        ingestIncomingMessages(id, rows(1, 250))

        await recoverWindowAfterGapResume(api, id)

        expect(loadedIds(id)).toEqual(rowIds(1, 250))
    })

    // Differs from tiann/hapi#3208: with #3207, the return to the end drops the recovery's page and the app reads the end again.
    it('shows live rows when the reader returns to the end during a gap recovery', async () => {
        const id = sessionId('loaded-rows-before-recovery-page')
        const recoveryPage = deferred<MessagesResponse>()
        const getMessages = vi.fn()
            .mockResolvedValueOnce(afterResponse([], {
                nextAfterAt: 700,
                nextAfterSeq: 700,
                snapshotHeadAt: 700,
                snapshotHeadSeq: 700
            }))
            .mockImplementationOnce(async () => await recoveryPage.promise)
            .mockResolvedValueOnce(latestRows(502, 701))
            .mockResolvedValue(afterResponse([], {
                nextAfterAt: 701,
                nextAfterSeq: 701,
                snapshotHeadAt: 701,
                snapshotHeadSeq: 701
            }))
        const api = createApi(getMessages)
        readFarBack(id)
        const recovery = recoverWindowAfterGapResume(api, id)
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(2))

        ingestIncomingMessages(id, rows(701, 701))
        setMessageViewMode(id, 'tail')
        const syncing = syncTailMessages(api, id, { ensureAfterCurrent: true })
        recoveryPage.resolve(latestRows(502, 701))
        await Promise.all([recovery, syncing])

        expect(loadedIds(id)).toEqual(rowIds(502, 701))
    })
})

describe('history view and older pagination', () => {
    it('appends while reading history, then compacts at the tail', () => {
        const id = sessionId('history-unseen')
        const initial = Array.from({ length: VISIBLE_WINDOW_SIZE }, (_, index) =>
            makeAgentMessage({ id: `initial-${index}`, seq: index + 1, at: index + 1 })
        )
        ingestIncomingMessages(id, initial)
        setMessageViewMode(id, 'history')

        ingestIncomingMessages(id, [
            makeAgentMessage({ id: 'new-1', seq: 401, at: 401 }),
            makeAgentMessage({ id: 'new-2', seq: 402, at: 402 })
        ])

        expect(getMessageWindowState(id).viewMode).toBe('history')
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toContain('new-2')

        setMessageViewMode(id, 'tail')
        const state = getMessageWindowState(id)
        expect(state.viewMode).toBe('tail')
        expect(state.messages).toHaveLength(VISIBLE_WINDOW_SIZE)
        expect(state.messages.at(-1)?.id).toBe('new-2')
    })

    it('keeps rows dropped during tail compaction available to older pagination', async () => {
        const id = sessionId('tail-compaction-cursor')
        ingestIncomingMessages(id, Array.from({ length: VISIBLE_WINDOW_SIZE }, (_, index) => {
            const seq = index + 1
            return makeAgentMessage({ id: `initial-${seq}`, seq, at: seq })
        }))
        setMessageViewMode(id, 'history')
        ingestIncomingMessages(id, [
            makeAgentMessage({ id: 'new-401', seq: 401, at: 401 }),
            makeAgentMessage({ id: 'new-402', seq: 402, at: 402 })
        ])

        setMessageViewMode(id, 'tail')
        expect(getMessageWindowState(id).hasMore).toBe(true)

        const getMessages = vi.fn(async () => beforeResponse([
            makeAgentMessage({ id: 'initial-1', seq: 1, at: 1 }),
            makeAgentMessage({ id: 'initial-2', seq: 2, at: 2 })
        ], {
            epoch: 0,
            hasMore: false,
            nextBeforeAt: 1,
            nextBeforeSeq: 1
        }))
        await fetchOlderMessages(createApi(getMessages), id)

        expect(getMessages).toHaveBeenCalledWith(id, {
            beforeAt: 3,
            beforeSeq: 3,
            limit: 200
        })
        expect(getMessageWindowState(id).messages).toHaveLength(VISIBLE_WINDOW_SIZE + 2)
    })

    it('falls back to a latest request after the bounded history window overflows', async () => {
        const id = sessionId('history-overflow')
        const initial = makeAgentMessage({ id: 'initial', seq: 1, at: 1 })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([initial], { epoch: 1 }))
            .mockResolvedValueOnce(latestResponse([
                makeAgentMessage({ id: 'latest', seq: 1_000, at: 1_000 })
            ], { epoch: 1 }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)
        setMessageViewMode(id, 'history')

        ingestIncomingMessages(id, Array.from({ length: HISTORY_WINDOW_SIZE + 10 }, (_, index) =>
            makeAgentMessage({ id: `overflow-${index}`, seq: index + 2, at: index + 2 })
        ))
        expect(getMessageWindowState(id).messages).toHaveLength(HISTORY_WINDOW_SIZE)

        setMessageViewMode(id, 'tail')
        await syncTailMessages(api, id)

        expect(getMessages.mock.calls[1]?.[1]).toEqual({ limit: 200 })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toContain('latest')
    })

    it('loads exactly one raw older page with the paired composite cursor', async () => {
        const id = sessionId('older-page')
        const latest = makeAgentMessage({ id: 'latest', seq: 10, at: 10_000 })
        const older = makeAgentMessage({ id: 'older', seq: 9, at: 9_000 })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([latest], {
                epoch: 4,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            }))
            .mockResolvedValueOnce(beforeResponse([older], {
                epoch: 4,
                hasMore: false,
                nextBeforeAt: 9_000,
                nextBeforeSeq: 9
            }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)
        await fetchOlderMessages(api, id)

        expect(getMessages).toHaveBeenCalledTimes(2)
        expect(getMessages.mock.calls[1]?.[1]).toEqual({
            beforeAt: 10_000,
            beforeSeq: 10,
            limit: 200
        })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['older', 'latest'])
    })

    it('advances the tail revision for live messages but not older-page loads', async () => {
        const id = sessionId('tail-revision')
        const latest = makeAgentMessage({ id: 'latest', seq: 10, at: 10_000 })
        const older = makeAgentMessage({ id: 'older', seq: 9, at: 9_000 })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([latest], {
                epoch: 4,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            }))
            .mockResolvedValueOnce(beforeResponse([older], {
                epoch: 4,
                hasMore: false,
                nextBeforeAt: 9_000,
                nextBeforeSeq: 9
            }))
        const api = createApi(getMessages)

        await syncTailMessages(api, id)
        const afterTailSync = getMessageWindowState(id).tailRevision
        setMessageViewMode(id, 'history')
        await fetchOlderMessages(api, id)

        expect(getMessageWindowState(id).tailRevision).toBe(afterTailSync)

        ingestIncomingMessages(id, [
            makeAgentMessage({ id: 'new-live', seq: 11, at: 11_000 })
        ])

        expect(getMessageWindowState(id).tailRevision).toBe(afterTailSync + 1)
    })

    it('leaves the window unchanged when the final older-page apply check rejects', async () => {
        const id = sessionId('older-page-apply-rejected')
        const latest = makeAgentMessage({ id: 'latest', seq: 10, at: 10_000 })
        const older = makeAgentMessage({ id: 'older', seq: 9, at: 9_000 })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([latest], {
                epoch: 4,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            }))
            .mockResolvedValueOnce(beforeResponse([older], {
                epoch: 4,
                hasMore: false,
                nextBeforeAt: 9_000,
                nextBeforeSeq: 9
            }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)
        const before = getMessageWindowState(id)

        const onBeforeApply = vi.fn(() => false)
        const outcome = await fetchOlderMessages(api, id, { onBeforeApply })

        expect(onBeforeApply).toHaveBeenCalledWith(before.historyVersion + 1)
        expect(outcome).toEqual({ kind: 'stopped', reason: 'invalidated' })
        expect(getMessageWindowState(id)).toMatchObject({
            messages: [latest],
            isLoadingMore: false,
            historyVersion: before.historyVersion
        })
    })

    it('advances through hidden older rows without retaining them in the visible window', async () => {
        const id = sessionId('hidden-older-page')
        const latest = makeAgentMessage({ id: 'latest', seq: 10, at: 10_000 })
        const hidden = makeHiddenAgentMessage({ id: 'hidden', seq: 9, at: 9_000 })
        const older = makeAgentMessage({ id: 'older', seq: 8, at: 8_000 })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([latest], {
                epoch: 4,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            }))
            .mockResolvedValueOnce(beforeResponse([hidden], {
                epoch: 4,
                hasMore: true,
                nextBeforeAt: 9_000,
                nextBeforeSeq: 9
            }))
            .mockResolvedValueOnce(beforeResponse([older], {
                epoch: 4,
                hasMore: false,
                nextBeforeAt: 8_000,
                nextBeforeSeq: 8
            }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        const hiddenOutcome = await fetchOlderMessages(api, id)
        expect(hiddenOutcome).toMatchObject({
            kind: 'applied',
            addedRenderableCount: 0
        })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['latest'])

        const visibleOutcome = await fetchOlderMessages(api, id)
        expect(visibleOutcome).toMatchObject({
            kind: 'applied',
            addedRenderableCount: 1
        })
        expect(getMessages.mock.calls[2]?.[1]).toMatchObject({
            beforeAt: 9_000,
            beforeSeq: 9
        })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['older', 'latest'])
    })

    it('discards an older response invalidated by a concurrent epoch reset', async () => {
        const id = sessionId('older-reset-race')
        const older = deferred<MessagesResponse>()
        const getMessages = vi.fn(async (_sessionId: string, options?: Parameters<ApiClient['getMessages']>[1]) => {
            if (options?.beforeAt !== undefined) {
                return await older.promise
            }
            if (options?.afterAt !== undefined) {
                return latestResponse([
                    makeAgentMessage({ id: 'fresh', seq: 20, at: 20_000 })
                ], { epoch: 2, reset: true })
            }
            return latestResponse([
                makeAgentMessage({ id: 'initial', seq: 10, at: 10_000 })
            ], {
                epoch: 1,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            })
        }) as ApiClient['getMessages']
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        const loadingOlder = fetchOlderMessages(api, id)
        await vi.waitFor(() => expect(getMessageWindowState(id).isLoadingMore).toBe(true))
        await syncTailMessages(api, id)
        expect(getMessageWindowState(id)).toMatchObject({
            epoch: 2,
            isLoadingMore: false
        })

        older.resolve(beforeResponse([
            makeAgentMessage({ id: 'stale-older', seq: 9, at: 9_000 })
        ], {
            epoch: 1,
            hasMore: false,
            nextBeforeAt: 9_000,
            nextBeforeSeq: 9
        }))
        expect(await loadingOlder).toEqual({ kind: 'stopped', reason: 'invalidated' })

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['fresh'])
        expect(getMessageWindowState(id).epoch).toBe(2)
    })

    it('treats an invalidated older request rejection as a stopped load', async () => {
        const id = sessionId('older-rejection-after-reset')
        const older = deferred<MessagesResponse>()
        const getMessages = vi.fn(async (_sessionId: string, options?: Parameters<ApiClient['getMessages']>[1]) => {
            if (options?.beforeAt !== undefined) {
                return await older.promise
            }
            if (options?.afterAt !== undefined) {
                return latestResponse([
                    makeAgentMessage({ id: 'fresh', seq: 20, at: 20_000 })
                ], { epoch: 2, reset: true })
            }
            return latestResponse([
                makeAgentMessage({ id: 'initial', seq: 10, at: 10_000 })
            ], {
                epoch: 1,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            })
        }) as ApiClient['getMessages']
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        const loadingOlder = fetchOlderMessages(api, id)
        await vi.waitFor(() => expect(getMessageWindowState(id).isLoadingMore).toBe(true))
        await syncTailMessages(api, id)

        older.reject(new Error('stale transport failure'))

        expect(await loadingOlder).toEqual({ kind: 'stopped', reason: 'invalidated' })
        expect(getMessageWindowState(id).warning).toBeNull()
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['fresh'])
    })

    it('rejects an older page that resolves after a reset request starts but before it applies', async () => {
        const id = sessionId('older-before-reset-response')
        const older = deferred<MessagesResponse>()
        const reset = deferred<MessagesResponse>()
        const getMessages = vi.fn(async (_sessionId: string, options?: Parameters<ApiClient['getMessages']>[1]) => {
            if (options?.beforeAt !== undefined) {
                return await older.promise
            }
            if (options?.afterAt !== undefined) {
                return await reset.promise
            }
            return latestResponse([
                makeAgentMessage({ id: 'initial', seq: 10, at: 10_000 })
            ], {
                epoch: 1,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            })
        }) as ApiClient['getMessages']
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        const loadingOlder = fetchOlderMessages(api, id)
        await vi.waitFor(() => expect(getMessageWindowState(id).isLoadingMore).toBe(true))
        const syncing = syncTailMessages(api, id)
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(3))

        older.resolve(beforeResponse([
            makeAgentMessage({ id: 'stale-older', seq: 9, at: 9_000 })
        ], {
            epoch: 1,
            hasMore: false,
            nextBeforeAt: 9_000,
            nextBeforeSeq: 9
        }))
        expect(await loadingOlder).toEqual({ kind: 'stopped', reason: 'invalidated' })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['initial'])

        reset.resolve(latestResponse([
            makeAgentMessage({ id: 'fresh', seq: 20, at: 20_000 })
        ], { epoch: 2, reset: true }))
        await syncing

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['fresh'])
        expect(getMessageWindowState(id).epoch).toBe(2)
    })

    it.each([
        { change: 'a new epoch', epoch: 2 },
        { change: 'late rows after a rewrite', epoch: 4, rewriteEpoch: 2 },
        { change: 'an earlier epoch', epoch: 0 }
    ])('ends the current coverage run when an older page discovers $change', async ({ epoch, rewriteEpoch }) => {
        const id = sessionId(`older-epoch-mismatch-${epoch}`)
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([
                makeAgentMessage({ id: 'initial', seq: 10, at: 10_000 })
            ], {
                epoch: 1,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            }))
            .mockResolvedValueOnce(beforeResponse([], {
                epoch,
                rewriteEpoch,
                hasMore: false,
                nextBeforeAt: null,
                nextBeforeSeq: null
            }))
            .mockResolvedValueOnce(latestResponse([
                makeAgentMessage({ id: 'fresh', seq: 20, at: 20_000 })
            ], { epoch }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        const loadedOlderPage = await fetchOlderMessages(api, id)

        expect(loadedOlderPage).toEqual({ kind: 'stopped', reason: 'epoch-reset' })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['fresh'])
        expect(getMessageWindowState(id).epoch).toBe(epoch)
    })

    it('keeps reading back when rows were only stored late', async () => {
        const id = sessionId('older-late-rows')
        const row = (seq: number) => makeAgentMessage({ id: `row-${seq}`, seq, at: seq * 1_000 })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestResponse([row(10)], {
                epoch: 1,
                hasMore: true,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10
            }))
            .mockResolvedValueOnce(beforeResponse([row(9)], {
                epoch: 2,
                rewriteEpoch: 1,
                hasMore: true,
                nextBeforeAt: 9_000,
                nextBeforeSeq: 9
            }))
            .mockResolvedValueOnce(beforeResponse([row(8)], {
                epoch: 4,
                rewriteEpoch: 1,
                hasMore: true,
                nextBeforeAt: 8_000,
                nextBeforeSeq: 8
            }))
            .mockResolvedValueOnce(latestResponse([
                makeAgentMessage({ id: 'missed', seq: 11, at: 9_500 }),
                row(10)
            ], { epoch: 4, reset: true }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        expect(await fetchOlderMessages(api, id)).toMatchObject({ kind: 'applied', hasMore: true })
        expect(await fetchOlderMessages(api, id)).toMatchObject({ kind: 'applied', hasMore: true })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['row-8', 'row-9', 'row-10'])

        // The tail sync still names the epoch of the loaded rows, so the hub
        // sends the late rows this client may have missed.
        await syncTailMessages(api, id)
        expect(getMessages).toHaveBeenLastCalledWith(id, expect.objectContaining({ afterSeq: 10, epoch: 1 }))
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['missed', 'row-10'])
        expect(getMessageWindowState(id).epoch).toBe(4)
    })

    it('protects regular conversation rows from an agent-run flood', () => {
        const id = sessionId('agent-run-budget')
        const root = makeUserMessage({ id: 'root', seq: 1, invokedAt: 1, createdAt: 1 })
        ingestIncomingMessages(id, [
            root,
            ...Array.from({ length: VISIBLE_WINDOW_SIZE + 1 }, (_, index) =>
                makeAgentRunMessage(`run-${index}`, index + 2, index + 2)
            )
        ])

        expect(getMessageWindowState(id).messages.some((message) => message.id === 'root')).toBe(true)
    })

    describe('with more subagent rows than the window holds', () => {
        const makeRows = (count: number, firstSeq: number, parentToolUseId?: string) => (
            Array.from({ length: count }, (_, index) => makeClaudeMessage({
                id: `row-${firstSeq + index}`,
                seq: firstSeq + index,
                parentToolUseId
            }))
        )
        const shownSeqs = (id: string) => getMessageWindowState(id).messages.map((message) => message.seq)

        it('keeps the conversation and the newest rows of the subagent', () => {
            const id = sessionId('subagent-flood')
            const conversation = makeRows(50, 1)
            const steps = makeRows(VISIBLE_WINDOW_SIZE * 2, 51, 'toolu_agent')

            ingestIncomingMessages(id, conversation)
            for (let index = 0; index < steps.length; index += 100) {
                ingestIncomingMessages(id, steps.slice(index, index + 100))
            }

            expect(shownSeqs(id)).toEqual(
                [...conversation, ...steps.slice(-(VISIBLE_WINDOW_SIZE - 50))].map((message) => message.seq)
            )
            expect(getMessageWindowState(id).hasMore).toBe(false)
        })

        it('trims the conversation once the subagent is down to half of the window', () => {
            const id = sessionId('subagent-half')
            const conversation = makeRows(VISIBLE_WINDOW_SIZE, 1)
            const steps = makeRows(VISIBLE_WINDOW_SIZE, VISIBLE_WINDOW_SIZE + 1, 'toolu_agent')

            ingestIncomingMessages(id, [...conversation, ...steps])

            const half = VISIBLE_WINDOW_SIZE / 2
            expect(shownSeqs(id)).toEqual(
                [...conversation.slice(-half), ...steps.slice(-half)].map((message) => message.seq)
            )
            expect(getMessageWindowState(id).hasMore).toBe(true)
        })

        it('leaves a quiet subagent its rows while another one floods the window', () => {
            const id = sessionId('subagent-quiet')
            const quiet = makeRows(10, 1, 'toolu_quiet')

            ingestIncomingMessages(id, [...quiet, ...makeRows(VISIBLE_WINDOW_SIZE * 2, 11, 'toolu_busy')])

            expect(shownSeqs(id).slice(0, 10)).toEqual(quiet.map((message) => message.seq))
        })

        it('keeps the call of a nested subagent and its result as long as its rows', () => {
            const id = sessionId('subagent-nested-call')
            const call = makeClaudeMessage({
                id: 'inner-call',
                seq: 1,
                parentToolUseId: 'toolu_outer',
                startsToolUseId: 'toolu_inner'
            })
            const launched = makeClaudeMessage({
                id: 'inner-launched',
                seq: 2,
                parentToolUseId: 'toolu_outer',
                resultOfToolUseId: 'toolu_inner'
            })

            ingestIncomingMessages(id, [
                call,
                launched,
                ...makeRows(VISIBLE_WINDOW_SIZE, 3, 'toolu_outer'),
                ...makeRows(VISIBLE_WINDOW_SIZE, VISIBLE_WINDOW_SIZE + 3, 'toolu_inner')
            ])

            expect(shownSeqs(id).slice(0, 2)).toEqual([1, 2])
        })

        it('drops a call together with its result', () => {
            const id = sessionId('subagent-call-pair')
            const inOuter = { parentToolUseId: 'toolu_outer' }

            ingestIncomingMessages(id, [
                makeClaudeMessage({ id: 'call', seq: 1, startsToolUseId: 'toolu_tool', ...inOuter }),
                makeClaudeMessage({ id: 'text', seq: 2, ...inOuter }),
                makeClaudeMessage({ id: 'result', seq: 3, resultOfToolUseId: 'toolu_tool', ...inOuter }),
                ...makeRows(VISIBLE_WINDOW_SIZE - 2, 4, 'toolu_outer')
            ])

            expect(shownSeqs(id).slice(0, 2)).toEqual([2, 4])
        })

        it('drops a call together with a result that sorts before it', () => {
            const id = sessionId('subagent-result-before-call')
            const inOuter = { parentToolUseId: 'toolu_outer' }

            ingestIncomingMessages(id, [
                makeClaudeMessage({ id: 'result', seq: 1, resultOfToolUseId: 'toolu_tool', ...inOuter }),
                makeClaudeMessage({ id: 'call', seq: 2, startsToolUseId: 'toolu_tool', ...inOuter }),
                ...makeRows(VISIBLE_WINDOW_SIZE - 1, 3, 'toolu_outer')
            ])

            expect(shownSeqs(id)[0]).toBe(3)
        })

        it('keeps a row with several results as long as one of the calls', () => {
            const id = sessionId('subagent-shared-result')
            const inOuter = { parentToolUseId: 'toolu_outer' }

            ingestIncomingMessages(id, [
                makeClaudeMessage({ id: 'call-1', seq: 1, startsToolUseId: 'toolu_1', ...inOuter }),
                makeClaudeMessage({ id: 'call-2', seq: 2, startsToolUseId: 'toolu_2', ...inOuter }),
                makeClaudeMessage({ id: 'results', seq: 3, resultOfToolUseId: ['toolu_1', 'toolu_2'], ...inOuter }),
                ...makeRows(VISIBLE_WINDOW_SIZE - 2, 4, 'toolu_outer')
            ])

            expect(shownSeqs(id).slice(0, 3)).toEqual([2, 3, 4])
        })

        it('keeps a result until its call is loaded', async () => {
            const id = sessionId('subagent-result-first')
            const inOuter = { parentToolUseId: 'toolu_outer' }
            const result = makeClaudeMessage({ id: 'result', seq: 10, resultOfToolUseId: 'toolu_inner', ...inOuter })

            ingestIncomingMessages(id, [result, ...makeRows(VISIBLE_WINDOW_SIZE * 2, 11, 'toolu_outer')])
            expect(shownSeqs(id)[0]).toBe(10)

            ingestIncomingMessages(id, [
                makeClaudeMessage({ id: 'call', seq: 1, startsToolUseId: 'toolu_inner', ...inOuter }),
                ...makeRows(5, 2, 'toolu_inner')
            ])
            expect(shownSeqs(id).slice(0, 7)).toEqual([1, 2, 3, 4, 5, 6, 10])
        })

        const pageOf = (messages: DecryptedMessage[], epoch = 4) => beforeResponse(messages, {
            epoch,
            hasMore: true,
            nextBeforeAt: messages[0]!.createdAt,
            nextBeforeSeq: messages[0]!.seq
        })
        const openAt = async (id: string, getMessages: ReturnType<typeof vi.fn>, seq = 900) => {
            const latest = makeClaudeMessage({ id: 'latest', seq })
            getMessages.mockResolvedValueOnce({ ...pageOf([latest]), page: { ...pageOf([latest]).page, direction: 'latest' } })
            const api = createApi(getMessages as ApiClient['getMessages'])
            await syncTailMessages(api, id)
            return api
        }

        it('reads on past pages that hold nothing else, up to the conversation', async () => {
            const id = sessionId('subagent-read-on')
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages)
            const { historyVersion } = getMessageWindowState(id)
            getMessages
                .mockResolvedValueOnce(pageOf([
                    ...makeRows(3, 800, 'toolu_agent'),
                    makeHiddenAgentMessage({ id: 'hidden', seq: 803, at: 803_000 })
                ]))
                .mockResolvedValueOnce(pageOf(makeRows(3, 700, 'toolu_agent')))
                .mockResolvedValueOnce(pageOf(makeRows(1, 600)))

            const outcome = await fetchOlderMessages(api, id)

            expect(getMessages.mock.calls.slice(1).map(([, query]) => query.beforeSeq)).toEqual([900, 800, 700])
            expect(outcome).toMatchObject({ kind: 'applied', hasMore: true, addedRenderableCount: 7 })
            expect(getMessageWindowState(id).historyVersion).toBe(historyVersion + 1)
            expect(shownSeqs(id)).toEqual([600, 700, 701, 702, 800, 801, 802, 900])

            getMessages.mockResolvedValueOnce(pageOf(makeRows(1, 500)))
            await fetchOlderMessages(api, id)
            expect(getMessages.mock.lastCall?.[1]).toMatchObject({ beforeSeq: 600 })
        })

        it('stops reading on at the start of the history', async () => {
            const id = sessionId('subagent-read-on-start')
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages)
            const page = pageOf(makeRows(3, 1, 'toolu_agent'))
            getMessages.mockResolvedValue({ ...page, page: { ...page.page, hasMore: false } })

            expect(await fetchOlderMessages(api, id)).toMatchObject({ kind: 'applied', hasMore: false })
            expect(getMessages).toHaveBeenCalledTimes(2)
        })

        it('stops reading on after five pages', async () => {
            const id = sessionId('subagent-read-on-limit')
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages)
            getMessages.mockImplementation(async (_sessionId, query) => (
                pageOf(makeRows(3, query.beforeSeq - 3, 'toolu_agent'))
            ))

            await fetchOlderMessages(api, id)

            expect(getMessages).toHaveBeenCalledTimes(6)
            expect(shownSeqs(id)[0]).toBe(885)
        })

        it.each([
            { loaded: 'five full pages of a subagent', conversation: 0, steps: 200 },
            { loaded: 'a page of conversation behind them', conversation: 200, steps: 0 }
        ])('keeps the loaded conversation when it reads $loaded', async ({ conversation, steps }) => {
            const id = sessionId(`subagent-read-on-full-${conversation}`)
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages, 2_001)
            setMessageViewMode(id, 'history')
            ingestIncomingMessages(id, makeRows(HISTORY_WINDOW_SIZE - 1, 2_002))
            const shown = shownSeqs(id)
            getMessages.mockImplementation(async (_sessionId, query) => {
                const isLast = getMessages.mock.calls.length === 6
                return pageOf(makeRows(200, query.beforeSeq - 200, isLast && conversation ? undefined : 'toolu_agent'))
            })

            await fetchOlderMessages(api, id)

            const added = [...makeRows(conversation, 1_001), ...makeRows(steps, 2_001 - steps)]
            expect(shownSeqs(id)).toEqual([...added.map((message) => message.seq), ...shown])
            expect(getMessageWindowState(id).requiresLatestReset).toBe(false)

            await fetchOlderMessages(api, id)
            expect(getMessages.mock.calls[6]?.[1]).toMatchObject({ beforeSeq: 1_001 })
        })

        it('fills the free room when it reads the steps of nested subagents', async () => {
            const id = sessionId('subagent-read-on-nested')
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages, 2_001)
            setMessageViewMode(id, 'history')
            ingestIncomingMessages(id, makeRows(HISTORY_WINDOW_SIZE - 1, 2_002))
            const shown = shownSeqs(id)
            const inOuter = { parentToolUseId: 'toolu_outer' }
            getMessages.mockImplementation(async (_sessionId, query) => (
                pageOf(Array.from({ length: 50 }, (_, index) => {
                    const seq = query.beforeSeq - 200 + index * 4
                    return [
                        makeClaudeMessage({ id: `call-${seq}`, seq, startsToolUseId: `toolu_${seq}`, ...inOuter }),
                        ...makeRows(2, seq + 1, `toolu_${seq}`),
                        makeClaudeMessage({ id: `result-${seq}`, seq: seq + 3, resultOfToolUseId: `toolu_${seq}`, ...inOuter })
                    ]
                }).flat())
            ))

            await fetchOlderMessages(api, id)

            expect(getMessages).toHaveBeenCalledTimes(6)
            expect(shownSeqs(id)).toEqual([...makeRows(200, 1_801).map((message) => message.seq), ...shown])
        })

        it('keeps the result of a call on the last page, even over the limit', async () => {
            const id = sessionId('subagent-read-on-split')
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages, 2_001)
            setMessageViewMode(id, 'history')
            ingestIncomingMessages(id, makeRows(HISTORY_WINDOW_SIZE - 1, 2_002))
            const shown = shownSeqs(id)
            const inOuter = { parentToolUseId: 'toolu_outer' }
            getMessages
                .mockResolvedValueOnce(pageOf([
                    makeClaudeMessage({ id: 'result', seq: 1_801, resultOfToolUseId: 'toolu_tool', ...inOuter }),
                    ...makeRows(199, 1_802, 'toolu_outer')
                ]))
                .mockResolvedValueOnce(pageOf([
                    ...makeRows(199, 1_601),
                    makeClaudeMessage({ id: 'call', seq: 1_800, startsToolUseId: 'toolu_tool', ...inOuter })
                ]))

            await fetchOlderMessages(api, id)

            const loaded = [...makeRows(201, 1_601).map((message) => message.seq), ...shown]
            expect(shownSeqs(id)).toEqual(loaded)
            expect(getMessageWindowState(id).requiresLatestReset).toBe(false)

            getMessages.mockImplementation(async (_sessionId, query) => (
                pageOf(makeRows(200, query.beforeSeq - 200, 'toolu_outer'))
            ))
            await fetchOlderMessages(api, id)

            expect(shownSeqs(id)).toEqual(loaded)
            expect(getMessageWindowState(id).requiresLatestReset).toBe(false)

            getMessages
                .mockResolvedValueOnce(pageOf(makeRows(200, 401, 'toolu_outer')))
                .mockResolvedValueOnce(pageOf(makeRows(1, 400)))
            await fetchOlderMessages(api, id)

            expect(shownSeqs(id)).toEqual([400, ...loaded.slice(0, 799)])
        })

        it('keeps the size of a window over the limit when the latest page adds a row', async () => {
            const id = sessionId('subagent-over-limit-late-row')
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages, 2_001)
            setMessageViewMode(id, 'history')
            ingestIncomingMessages(id, makeRows(HISTORY_WINDOW_SIZE - 1, 2_002))
            const inOuter = { parentToolUseId: 'toolu_outer' }
            getMessages
                .mockResolvedValueOnce(pageOf([
                    makeClaudeMessage({ id: 'result', seq: 1_801, resultOfToolUseId: 'toolu_tool', ...inOuter }),
                    ...makeRows(199, 1_802, 'toolu_outer')
                ]))
                .mockResolvedValueOnce(pageOf([
                    ...makeRows(199, 1_601),
                    makeClaudeMessage({ id: 'call', seq: 1_800, startsToolUseId: 'toolu_tool', ...inOuter })
                ]))
            await fetchOlderMessages(api, id)
            const { messages, epoch } = getMessageWindowState(id)
            expect(messages).toHaveLength(801)

            const newest = messages.at(-1)!
            const late = { ...makeClaudeMessage({ id: 'late', seq: 5_000 }), createdAt: 2_590_500, invokedAt: 2_590_500 }
            const head = { snapshotHeadAt: newest.invokedAt!, snapshotHeadSeq: newest.seq! }
            getMessages
                .mockResolvedValueOnce(afterResponse([], {
                    epoch: epoch!, nextAfterAt: newest.invokedAt!, nextAfterSeq: newest.seq!, ...head
                }))
                .mockResolvedValueOnce(latestResponse([...messages.slice(-10), late], {
                    epoch: epoch!, hasMore: true, nextBeforeAt: messages.at(-10)!.invokedAt!, nextBeforeSeq: messages.at(-10)!.seq!, ...head
                }))
            await recoverWindowAfterGapResume(api, id)
            expect(shownSeqs(id)).toHaveLength(801)
            expect(shownSeqs(id).slice(-3)).toEqual([2_597, 2_598, 2_599])
            expect(shownSeqs(id)).toContain(5_000)
        })

        it('does not grow with the results that are loaded before their calls', async () => {
            const id = sessionId('subagent-read-on-again')
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages, 10_001)
            setMessageViewMode(id, 'history')
            ingestIncomingMessages(id, makeRows(HISTORY_WINDOW_SIZE - 1, 10_002))
            getMessages.mockResolvedValueOnce(pageOf(makeRows(200, 9_801)))
            await fetchOlderMessages(api, id)
            const full = shownSeqs(id)
            // Every other load starts with the results of two calls that only the next one brings.
            getMessages.mockImplementation(async (_sessionId, query) => pageOf(Array.from({ length: 200 }, (_, index) => {
                const seq = query.beforeSeq - 200 + index
                const isCall = [799, 800].includes(seq % 2_000)
                const isResult = [801, 802].includes(seq % 2_000)
                return makeClaudeMessage({
                    id: `r-${seq}`,
                    seq,
                    parentToolUseId: 'toolu_agent',
                    startsToolUseId: isCall ? `toolu_${seq}` : undefined,
                    resultOfToolUseId: isResult ? `toolu_${seq - 2}` : undefined
                })
            })))

            for (const results of [[8_801, 8_802], [], [6_801, 6_802], []]) {
                await fetchOlderMessages(api, id)
                expect(shownSeqs(id)).toEqual([...results, ...full])
            }
            expect(full).toHaveLength(800)
        })

        it('keeps a hundred results at most while their calls do not come', async () => {
            const id = sessionId('subagent-read-on-without-calls')
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages, 10_001)
            setMessageViewMode(id, 'history')
            ingestIncomingMessages(id, makeRows(HISTORY_WINDOW_SIZE - 1, 10_002))
            getMessages.mockResolvedValueOnce(pageOf(makeRows(200, 9_801)))
            await fetchOlderMessages(api, id)
            const full = shownSeqs(id)
            getMessages.mockImplementation(async (_sessionId, query) => pageOf(Array.from({ length: 200 }, (_, index) => {
                const seq = query.beforeSeq - 200 + index
                const resultOfToolUseId = index < 15 ? `toolu_${seq}` : undefined
                return makeClaudeMessage({ id: `r-${seq}`, seq, parentToolUseId: 'toolu_agent', resultOfToolUseId })
            })))

            for (const results of [75, 100, 100]) {
                await fetchOlderMessages(api, id)
                expect(shownSeqs(id)).toHaveLength(results + 800)
                expect(shownSeqs(id).slice(results)).toEqual(full)
            }
        })

        describe('after the newest rows were cut off', () => {
            const openCut = async (id: string) => {
                const getMessages = vi.fn()
                const api = await openAt(id, getMessages, 2_001)
                setMessageViewMode(id, 'history')
                ingestIncomingMessages(id, makeRows(HISTORY_WINDOW_SIZE - 1, 2_002))
                getMessages.mockImplementation(async (_sessionId, query) => pageOf([
                    ...makeRows(1, query.beforeSeq - 200),
                    ...makeRows(199, query.beforeSeq - 199, 'toolu_agent')
                ]))
                await fetchOlderMessages(api, id)
                await fetchOlderMessages(api, id)
                expect(shownSeqs(id)).toEqual(makeRows(800, 1_601).map((message) => message.seq))
                expect(getMessageWindowState(id).requiresLatestReset).toBe(true)
                return api
            }

            it('leaves out live rows, which would leave a gap', async () => {
                const id = sessionId('subagent-cut-live')
                await openCut(id)

                ingestIncomingMessages(id, [...makeRows(1, 5_000, 'toolu_other'), ...makeRows(1, 5_001)])

                expect(shownSeqs(id)).toEqual(makeRows(800, 1_601).map((message) => message.seq))
            })

            it('still trims subagent rows first when it loads older messages', async () => {
                const id = sessionId('subagent-cut-older')
                const api = await openCut(id)

                await fetchOlderMessages(api, id)

                expect(shownSeqs(id).at(-1)).toBe(2_397)
            })
        })

        it('keeps the pages it has when a later one fails', async () => {
            const id = sessionId('subagent-read-on-fails')
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages)
            getMessages
                .mockResolvedValueOnce(pageOf(makeRows(3, 800, 'toolu_agent')))
                .mockRejectedValue(new Error('offline'))

            expect(await fetchOlderMessages(api, id)).toMatchObject({ kind: 'applied', hasMore: true })
            expect(shownSeqs(id)).toEqual([800, 801, 802, 900])

            expect(await fetchOlderMessages(api, id)).toMatchObject({ kind: 'failed' })
            expect(getMessages.mock.lastCall?.[1]).toMatchObject({ beforeSeq: 800 })
        })

        it('stops reading on when the window is reset meanwhile', async () => {
            const id = sessionId('subagent-read-on-invalidated')
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages)
            getMessages.mockImplementation(async () => {
                clearMessageWindow(id)
                return pageOf(makeRows(3, 800, 'toolu_agent'))
            })

            expect(await fetchOlderMessages(api, id)).toEqual({ kind: 'stopped', reason: 'invalidated' })
            expect(getMessages).toHaveBeenCalledTimes(2)
        })

        it('stops reading on when the epoch changes, so that no page is skipped', async () => {
            const id = sessionId('subagent-read-on-epoch')
            const getMessages = vi.fn()
            const api = await openAt(id, getMessages)
            getMessages
                .mockResolvedValueOnce(pageOf(makeRows(3, 800, 'toolu_agent')))
                .mockResolvedValue(pageOf(makeRows(3, 700, 'toolu_agent'), 5))

            expect(await fetchOlderMessages(api, id)).toMatchObject({ kind: 'applied', hasMore: true })
            expect(shownSeqs(id)).toEqual([800, 801, 802, 900])

            expect(await fetchOlderMessages(api, id)).toEqual({ kind: 'stopped', reason: 'epoch-reset' })
            expect(getMessages.mock.calls[3]?.[1]).toMatchObject({ beforeSeq: 800 })
        })
    })

    it('keeps the Agent tool call whose sidechain rows survive the trim', async () => {
        const id = sessionId('subagent-parent')
        const claudeOutput = (msgId: string, seq: number, data: Record<string, unknown>) => ({
            id: msgId,
            seq,
            localId: null,
            content: { role: 'agent', content: { type: 'output', data } },
            createdAt: seq,
            invokedAt: seq
        } as DecryptedMessage)
        const parent = claudeOutput('agent-call', 1, {
            type: 'assistant',
            uuid: 'agent-call',
            message: { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_agent', name: 'Agent', input: { prompt: 'work' } }] }
        })
        const conversation = Array.from({ length: VISIBLE_WINDOW_SIZE }, (_, index) => (
            makeAgentMessage({ id: `answer-${index}`, seq: index + 2, at: index + 2 })
        ))
        const sidechain = Array.from({ length: 5 }, (_, index) => claudeOutput(`side-${index}`, VISIBLE_WINDOW_SIZE + index + 2, {
            type: 'assistant',
            uuid: `side-${index}`,
            isSidechain: true,
            parentToolUseId: 'toolu_agent',
            message: { role: 'assistant', content: [{ type: 'text', text: `step ${index}` }] }
        }))
        ingestIncomingMessages(id, [parent, ...conversation, ...sidechain])

        const state = getMessageWindowState(id)
        expect(state.messages.some((message) => message.id === 'agent-call')).toBe(true)
        expect(state.messages).toHaveLength(VISIBLE_WINDOW_SIZE + 1)

        // Paging older resumes at the window edge, not at the pinned parent.
        setMessageViewMode(id, 'history')
        const getMessages = vi.fn().mockResolvedValue(beforeResponse(
            [parent, ...conversation.slice(0, 5)],
            { nextBeforeAt: null, nextBeforeSeq: null }
        ))
        await fetchOlderMessages(createApi(getMessages), id)
        expect(getMessages.mock.calls[0]?.[1]).toMatchObject({ beforeSeq: 7 })
        expect(getMessageWindowState(id).messages).toHaveLength(VISIBLE_WINDOW_SIZE + 6)

        // Compacting back to the tail and trimming again keeps both invariants.
        setMessageViewMode(id, 'tail')
        ingestIncomingMessages(id, [claudeOutput('side-next', VISIBLE_WINDOW_SIZE + 7, {
            type: 'assistant',
            uuid: 'side-next',
            isSidechain: true,
            parentToolUseId: 'toolu_agent',
            message: { role: 'assistant', content: [{ type: 'text', text: 'next step' }] }
        })])
        const compacted = getMessageWindowState(id)
        expect(compacted.messages.some((message) => message.id === 'agent-call')).toBe(true)
        expect(compacted.messages[0]?.seq).toBe(9)
        expect(compacted.messages).toHaveLength(VISIBLE_WINDOW_SIZE)

        await fetchOlderMessages(createApi(getMessages), id)
        expect(getMessages.mock.calls[1]?.[1]).toMatchObject({ beforeSeq: 9 })
    })
})

describe('subagents whose call is older than the loaded messages', () => {
    const call = makeClaudeMessage({ id: 'task-call', seq: 7, startsToolUseId: 'toolu_agent' })
    const launched = makeClaudeMessage({ id: 'launched', seq: 8, resultOfToolUseId: 'toolu_agent' })
    const answer = makeClaudeMessage({ id: 'answer', seq: 500 })
    const steps = [501, 502].map((seq) => (
        makeClaudeMessage({ id: `step-${seq}`, seq, parentToolUseId: 'toolu_agent' })
    ))
    const latestPage = (messages: DecryptedMessage[], subagentCalls?: DecryptedMessage[]): MessagesResponse => ({
        ...latestResponse(messages, {
            hasMore: true,
            nextBeforeAt: messages[0]!.createdAt,
            nextBeforeSeq: messages[0]!.seq
        }),
        subagentCalls
    })
    const lastPage = (messages: DecryptedMessage[] = []) => (
        beforeResponse(messages, { nextBeforeAt: null, nextBeforeSeq: null })
    )
    const conversation = (from: number, to: number) => Array.from({ length: to - from + 1 }, (_, index) => (
        makeClaudeMessage({ id: `answer-${from + index}`, seq: from + index })
    ))
    const shownIds = (id: string) => getMessageWindowState(id).messages.map((message) => message.id)
    const shownBlocks = (id: string) => reduceChatBlocks(
        getMessageWindowState(id).messages.flatMap((message) => normalizeDecryptedMessage(message) ?? []),
        null
    ).blocks

    it('shows the cards of a page that holds nothing but subagent rows', async () => {
        const id = sessionId('subagent-rows-only')
        const respond = (subagentCalls?: DecryptedMessage[]) => vi.fn()
            .mockResolvedValueOnce(latestPage(steps, subagentCalls))
            .mockResolvedValueOnce(lastPage())

        await syncTailMessages(createApi(respond()), id)
        expect(shownBlocks(id)).toEqual([])

        clearMessageWindow(id)
        await syncTailMessages(createApi(respond([call])), id)
        expect(shownBlocks(id)).toMatchObject([
            { kind: 'tool-call', children: [{ text: 'step-501' }, { text: 'step-502' }] }
        ])
    })

    it('shows the card at the first loaded row and pages older from the page itself', async () => {
        const id = sessionId('subagent-call-placed')
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestPage([answer, ...steps], [call, launched]))
            .mockResolvedValueOnce(lastPage())
        const api = createApi(getMessages)

        await syncTailMessages(api, id)
        expect(shownIds(id)).toEqual(['answer', 'task-call', 'launched', 'step-501', 'step-502'])
        expect(shownBlocks(id)).toMatchObject([{ text: 'answer' }, { tool: { state: 'completed' } }])

        await fetchOlderMessages(api, id)
        expect(getMessages.mock.calls[1]?.[1]).toMatchObject({ beforeAt: 500_000, beforeSeq: 500 })
    })

    it('shows nested subagents inside the finished card of the first one', async () => {
        const id = sessionId('subagent-call-nested')
        const makeCall = (seq: number, parentToolUseId: string, startsToolUseId: string) => (
            makeClaudeMessage({ id: startsToolUseId, seq, parentToolUseId, startsToolUseId })
        )
        const nested = [makeCall(8, 'toolu_agent', 'toolu_middle'), makeCall(9, 'toolu_middle', 'toolu_inner')]
        const finished = makeClaudeMessage({ id: 'finished', seq: 10, resultOfToolUseId: 'toolu_agent' })
        const innerSteps = [501, 502].map((seq) => (
            makeClaudeMessage({ id: `step-${seq}`, seq, parentToolUseId: 'toolu_inner' })
        ))

        await syncTailMessages(createApi(async () => (
            latestPage([answer, ...innerSteps], [call, ...nested, finished])
        )), id)

        expect(shownBlocks(id)).toMatchObject([
            { text: 'answer' },
            {
                tool: { state: 'completed' },
                children: [{ children: [{ children: [{ text: 'step-501' }, { text: 'step-502' }] }] }]
            }
        ])
    })

    it.each([
        ['moves the card to its own place when the call loads at the tail', 'tail', ['task-call', 'launched', 'said', 'answer', 'step-501', 'step-502']],
        ['leaves the card in place when reading back reaches the call', 'history', ['said', 'answer', 'task-call', 'launched', 'step-501', 'step-502']]
    ] as const)('%s', async (_name, viewMode, expected) => {
        const id = sessionId(`subagent-call-reached-${viewMode}`)
        const api = createApi(vi.fn()
            .mockResolvedValueOnce(latestPage([answer, ...steps], [call, launched]))
            .mockResolvedValueOnce(lastPage([call, launched, makeClaudeMessage({ id: 'said', seq: 9 })])))
        await syncTailMessages(api, id)

        setMessageViewMode(id, viewMode)
        await fetchOlderMessages(api, id)

        expect(shownIds(id)).toEqual(expected)
    })

    it.each([
        ['goes back to its call when reading back trims its place', 500, 'answer-1302', ['late-call', 'late-result']],
        ['leaves the window when reading back also trims its call', 800, 'answer-1000', []]
    ])('the card %s', async (_name, olderCount, newest, expected) => {
        const id = sessionId(`subagent-call-place-trimmed-${olderCount}`)
        const placed = [
            makeClaudeMessage({ id: 'late-call', seq: 1_150, startsToolUseId: 'toolu_late' }),
            makeClaudeMessage({ id: 'late-result', seq: 1_151, resultOfToolUseId: 'toolu_late' })
        ]
        const lateSteps = [1_599, 1_600].map((seq) => (
            makeClaudeMessage({ id: `step-${seq}`, seq, parentToolUseId: 'toolu_late' })
        ))
        const api = createApi(vi.fn()
            .mockResolvedValueOnce(latestPage([...conversation(1_301, 1_598), ...lateSteps], placed))
            .mockResolvedValueOnce(beforeResponse(
                [...conversation(1_001, 1_149), ...placed, ...conversation(1_152, 1_300)],
                { nextBeforeAt: 1_001_000, nextBeforeSeq: 1_001, hasMore: true }
            ))
            .mockResolvedValueOnce(lastPage(conversation(1_001 - olderCount, 1_000))))
        await syncTailMessages(api, id)
        setMessageViewMode(id, 'history')

        await fetchOlderMessages(api, id)
        expect(shownIds(id).slice(-4)).toEqual(['late-call', 'late-result', 'step-1599', 'step-1600'])

        await fetchOlderMessages(api, id)
        const shown = shownIds(id)
        expect(shown.at(-1)).toBe(newest)
        const beforeCall = shown.indexOf('answer-1149')
        expect(shown.filter((shownId) => !shownId.startsWith('answer-'))).toEqual(expected)
        expect(shown.slice(beforeCall + 1, beforeCall + 1 + expected.length)).toEqual(expected)
    })

    it.each([
        ['goes back to a call at the very start of the loaded rows when the older page trims its place', 700, true],
        ['stays where it is when a live message arrives in a full window', 900, false]
    ])('the card %s', async (_name, start, moves) => {
        const id = sessionId(`subagent-call-at-the-start-${start}`)
        const placed = [
            makeClaudeMessage({ id: 'late-call', seq: start, startsToolUseId: 'toolu_late' }),
            makeClaudeMessage({ id: 'late-result', seq: start + 1, resultOfToolUseId: 'toolu_late' })
        ]
        const lateSteps = [1_599, 1_600].map((seq) => (
            makeClaudeMessage({ id: `step-${seq}`, seq, parentToolUseId: 'toolu_late' })
        ))
        const api = createApi(vi.fn()
            .mockResolvedValueOnce(latestPage([...conversation(1_301, 1_598), ...lateSteps], placed))
            .mockResolvedValueOnce(beforeResponse(
                [...placed, ...conversation(start + 2, 1_300)],
                { nextBeforeAt: start * 1_000, nextBeforeSeq: start, hasMore: true }
            )))
        await syncTailMessages(api, id)
        setMessageViewMode(id, 'history')

        await fetchOlderMessages(api, id)
        ingestIncomingMessages(id, conversation(1_601, 1_601))

        const card = ['late-call', 'late-result']
        const shown = shownIds(id)
        expect(shown.slice(0, 3)).toEqual(moves
            ? [...card, `answer-${start + 2}`]
            : [902, 903, 904].map((seq) => `answer-${seq}`))
        expect(shown.slice(-4)).toEqual(moves
            ? [1_498, 1_499, 1_500, 1_501].map((seq) => `answer-${seq}`)
            : [...card, 'step-1599', 'step-1600'])
    })

    it('shows the card at the result of the call when that comes before the steps', async () => {
        const id = sessionId('subagent-result-loaded')
        const said = makeClaudeMessage({ id: 'said', seq: 497 })
        const launch = makeClaudeMessage({ id: 'launch', seq: 498, startsToolUseId: 'toolu_agent' })
        const result = makeClaudeMessage({ id: 'launch-result', seq: 499, resultOfToolUseId: 'toolu_agent' })
        const card = { tool: { state: 'completed' }, children: [{ text: 'step-501' }, { text: 'step-502' }] }
        const api = createApi(vi.fn()
            .mockResolvedValueOnce(latestPage([result, answer, ...steps], [launch]))
            .mockResolvedValueOnce(lastPage([said, launch])))

        await syncTailMessages(api, id)
        expect(shownBlocks(id)).toMatchObject([card, { text: 'answer' }])

        setMessageViewMode(id, 'history')
        await fetchOlderMessages(api, id)
        expect(shownBlocks(id)).toMatchObject([{ text: 'said' }, card, { text: 'answer' }])
    })

    it('shows the card at the first step when the result of the call comes later', async () => {
        const id = sessionId('subagent-result-after-steps')
        const page = latestPage([
            steps[0]!,
            makeClaudeMessage({ id: 'said', seq: 502 }),
            makeClaudeMessage({ id: 'result', seq: 503, resultOfToolUseId: 'toolu_agent' })
        ], [call])

        await syncTailMessages(createApi(async () => page), id)

        expect(shownBlocks(id)).toMatchObject([
            { tool: { state: 'completed' }, children: [{ text: 'step-501' }] },
            { text: 'said' }
        ])
    })

    it('reads forward from the last loaded message when the card lost its rows', async () => {
        const id = sessionId('subagent-call-at-the-cut')
        const lateSteps = [1_801, 1_802].map((seq) => (
            makeClaudeMessage({ id: `step-${seq}`, seq, parentToolUseId: 'toolu_agent' })
        ))
        const getMessages = vi.fn()
            .mockResolvedValueOnce(latestPage([...conversation(1_602, 1_800), ...lateSteps], [call]))
            .mockResolvedValueOnce(lastPage(conversation(1_002, 1_601)))
            .mockResolvedValueOnce(afterResponse(lateSteps, {
                nextAfterAt: 1_802_000,
                nextAfterSeq: 1_802,
                snapshotHeadAt: 1_802_000,
                snapshotHeadSeq: 1_802
            }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)
        setMessageViewMode(id, 'history')
        setMessageWindowTargetLock(id, true)

        await fetchOlderMessages(api, id)
        expect(shownIds(id).slice(-2)).toEqual(['answer-1800', 'task-call'])

        await fetchNewerMessages(api, id)
        expect(getMessages.mock.lastCall?.[1]).toMatchObject({ afterAt: 1_800_000, afterSeq: 1_800 })
        expect(shownBlocks(id).at(-1)).toMatchObject({ children: [{ text: 'step-1801' }, { text: 'step-1802' }] })
        setMessageWindowTargetLock(id, false)
    })

    it('shows the card of a subagent that wrote its first steps while the connection was lost', async () => {
        const id = sessionId('subagent-call-recovery')
        const api = createApi(vi.fn()
            .mockResolvedValueOnce(latestPage([answer]))
            .mockResolvedValueOnce(afterResponse(steps, {
                nextAfterAt: 502_000,
                nextAfterSeq: 502,
                snapshotHeadAt: 502_000,
                snapshotHeadSeq: 502
            }))
            .mockResolvedValueOnce(latestPage([answer, ...steps], [call])))
        await syncTailMessages(api, id)

        await recoverWindowAfterGapResume(api, id)

        expect(shownBlocks(id)).toMatchObject([
            { text: 'answer' },
            { children: [{ text: 'step-501' }, { text: 'step-502' }] }
        ])
    })

    it('does not move a card whose call is loaded', async () => {
        const id = sessionId('subagent-call-loaded')
        const next = makeClaudeMessage({ id: 'step-503', seq: 503, parentToolUseId: 'toolu_agent' })
        const api = createApi(vi.fn()
            .mockResolvedValueOnce(latestPage([call, answer, ...steps]))
            .mockResolvedValueOnce(afterResponse([next], {
                nextAfterAt: 503_000,
                nextAfterSeq: 503,
                snapshotHeadAt: 503_000,
                snapshotHeadSeq: 503
            }))
            .mockResolvedValueOnce(latestPage([next], [call])))
        await syncTailMessages(api, id)

        await recoverWindowAfterGapResume(api, id)

        expect(shownIds(id)).toEqual(['task-call', 'answer', 'step-501', 'step-502', 'step-503'])
    })

    it('places the card in the new window when it moved during a re-entry refresh', async () => {
        const id = sessionId('subagent-call-moved')
        const flood = Array.from({ length: VISIBLE_WINDOW_SIZE }, (_, index) => (
            makeClaudeMessage({ id: `step-${index + 8}`, seq: index + 8, parentToolUseId: 'toolu_agent' })
        ))
        await syncTailMessages(createApi(async () => latestPage([call, ...flood])), id)

        const refresh = deferred<MessagesResponse>()
        activateMessageWindow(id)
        const sync = syncTailMessages(createApi(() => refresh.promise), id)
        ingestIncomingMessages(id, [steps[0]!])
        refresh.resolve(latestPage([answer, ...steps], [call]))
        await sync

        expect(shownIds(id)).toEqual(['answer', 'task-call', 'step-501', 'step-502'])
    })

    it('moves the card of a trimmed call down to the rows that are left', async () => {
        const id = sessionId('subagent-call-trimmed')
        const conversation = Array.from({ length: VISIBLE_WINDOW_SIZE - 1 }, (_, index) => (
            makeClaudeMessage({ id: `answer-${index + 9}`, seq: index + 9 })
        ))

        ingestIncomingMessages(id, [call, launched, ...conversation, ...steps])

        const shown = shownIds(id)
        expect(shown[0]).toBe('answer-10')
        expect(shown.slice(-4)).toEqual(['task-call', 'launched', 'step-501', 'step-502'])

        const getMessages = vi.fn().mockResolvedValue(lastPage())
        await fetchOlderMessages(createApi(getMessages), id)
        expect(getMessages.mock.calls[0]?.[1]).toMatchObject({ beforeSeq: 10 })
    })
})

describe('reading forward from a context window', () => {
    it('reports more newer messages when the context stops short of the head', async () => {
        const id = sessionId('context-forward-flag')
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const api = createApi(vi.fn(async () => latestResponse([])))
        api.getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))

        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

        // The head is recorded for tail sync, but the window itself ends at 40.
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
    })

    it('does not offer forward loading when the context already reaches the head', async () => {
        const id = sessionId('context-forward-at-head')
        const target = makeAgentMessage({ id: 'target', seq: 100, at: 100_000 })
        const api = createApi(vi.fn(async () => latestResponse([])))
        api.getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 100_000,
            nextBeforeSeq: 100,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))

        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)
    })

    it('loads a bounded newer page and keeps going until the head is reached', async () => {
        const id = sessionId('context-forward-paging')
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

        // First forward page stops mid-gap: still short of seq 100.
        getMessages.mockResolvedValueOnce(afterResponse([
            makeAgentMessage({ id: 'mid', seq: 60, at: 60_000 })
        ], {
            epoch: 7,
            hasMore: true,
            nextAfterAt: 60_000,
            nextAfterSeq: 60,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100
        }))
        const first = await fetchNewerMessages(api, id)

        expect(getMessages.mock.calls[0]?.[1]).toMatchObject({ afterAt: 40_000, afterSeq: 40 })
        expect(first.kind).toBe('loaded')
        expect(getMessageWindowState(id).messages.map((m) => m.id)).toEqual(['target', 'mid'])
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)

        // Second page reaches the head: forward loading is done.
        getMessages.mockResolvedValueOnce(afterResponse([
            makeAgentMessage({ id: 'head', seq: 100, at: 100_000 })
        ], {
            epoch: 7,
            hasMore: false,
            nextAfterAt: 100_000,
            nextAfterSeq: 100,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100
        }))
        const second = await fetchNewerMessages(api, id)

        expect(getMessages.mock.calls[1]?.[1]).toMatchObject({ afterAt: 60_000, afterSeq: 60 })
        expect(second.kind).toBe('caught-up')
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)
        expect(getMessageWindowState(id).messages.map((m) => m.id)).toEqual(['target', 'mid', 'head'])
    })

    it.each([
        ['with more pages', true, 100],
        ['on the last page', false, 60]
    ])('leaves a stale queued prompt acked past the forward page to the next one, %s', async (_, hasMore, headSeq) => {
        const id = sessionId(`context-forward-stale-queued-ack-${headSeq}`)
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: headSeq * 1_000,
            snapshotHeadSeq: headSeq,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

        // The prompt was consumed before this page response arrived, but the
        // response still lists it as queued.
        markMessagesConsumed(id, ['p-local'], 90_000)

        getMessages.mockResolvedValueOnce(afterResponse([
            makeAgentMessage({ id: 'mid', seq: 60, at: 60_000 }),
            makeUserMessage({ id: 'p1', localId: 'p-local', seq: null, createdAt: 50_000, invokedAt: null, status: 'queued' })
        ], {
            epoch: 7,
            hasMore,
            nextAfterAt: 60_000,
            nextAfterSeq: 60,
            snapshotHeadAt: headSeq * 1_000,
            snapshotHeadSeq: headSeq
        }))
        const first = await fetchNewerMessages(api, id)

        expect(first.kind).toBe('loaded')
        expect(getMessageWindowState(id).messages.map((m) => m.id)).toEqual(['target', 'mid'])
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)

        getMessages.mockResolvedValueOnce(afterResponse([
            makeUserMessage({ id: 'p1', localId: 'p-local', seq: null, createdAt: 50_000, invokedAt: null, status: 'queued' }),
            makeAgentMessage({ id: 'head', seq: 100, at: 100_000 })
        ], {
            epoch: 7,
            hasMore: false,
            nextAfterAt: 100_000,
            nextAfterSeq: 100,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100
        }))
        const second = await fetchNewerMessages(api, id)

        expect(second.kind).toBe('caught-up')
        expect(getMessageWindowState(id).messages.map((m) => m.id)).toEqual(['target', 'mid', 'p1', 'head'])
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)
    })

    it('keeps paging forward when rows were only stored late', async () => {
        const id = sessionId('context-forward-late-rows')
        const getMessages = vi.fn().mockResolvedValueOnce(afterResponse([
            makeAgentMessage({ id: 'mid', seq: 60, at: 60_000 })
        ], {
            epoch: 9,
            rewriteEpoch: 7,
            hasMore: true,
            nextAfterAt: 60_000,
            nextAfterSeq: 60,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100
        }))
        const api = createApi(getMessages, async () => contextResponse([
            makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        ], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))
        await loadMessageContext(api, id, 'target')

        expect(await fetchNewerMessages(api, id)).toEqual({ kind: 'loaded', added: 1 })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['target', 'mid'])
    })

    it('ignores a concurrently streamed head row when advancing the cursor', async () => {
        const id = sessionId('context-forward-sse-race')
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

        // A live row lands at the head while the reader is still mid-history.
        ingestIncomingMessages(id, [
            makeAgentMessage({ id: 'live', seq: 1_001, at: 1_001_000 })
        ])

        getMessages.mockResolvedValueOnce(afterResponse([
            makeAgentMessage({ id: 'mid', seq: 60, at: 60_000 })
        ], {
            epoch: 7,
            hasMore: true,
            nextAfterAt: 60_000,
            nextAfterSeq: 60,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100
        }))
        const outcome = await fetchNewerMessages(api, id)

        // The cursor follows the page boundary, not the streamed row, so the
        // gap between 60 and the head is still reachable.
        expect(outcome.kind).toBe('loaded')
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
        getMessages.mockResolvedValueOnce(afterResponse([], {
            epoch: 7,
            hasMore: true,
            nextAfterAt: 80_000,
            nextAfterSeq: 80,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100
        }))
        await fetchNewerMessages(api, id)
        expect(getMessages.mock.calls[1]?.[1]).toMatchObject({ afterAt: 60_000, afterSeq: 60 })
    })

    it('keeps forward loading available when the context carries a queued prompt', async () => {
        const id = sessionId('context-forward-queued')
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        // The hub appends pending prompts to context responses out-of-band;
        // they carry a real seq at the session head and must not be mistaken
        // for the bounded window's own pagination boundary.
        const queued = makeUserMessage({
            id: 'queued-server',
            localId: 'queued-server',
            seq: 1_001,
            createdAt: 1_001_000,
            invokedAt: null,
            status: 'queued'
        })
        const api = createApi(vi.fn(async () => latestResponse([])))
        api.getMessageContext = vi.fn(async () => contextResponse([target, queued], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))

        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

        // Without excluding the queued row the cursor would jump to 1001 and
        // report caught-up, stranding messages 41-100.
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
    })

    it('clamps the forward cursor when older loading evicts newer rows', async () => {
        const id = sessionId('context-forward-evicted')
        const target = makeAgentMessage({ id: 'target', seq: 1_000, at: 1_000_000 })
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => contextResponse([
            target,
            makeAgentMessage({ id: 'ctx-newest', seq: 1_020, at: 1_020_000 })
        ], {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 1_000_000,
            nextBeforeSeq: 1_000,
            snapshotHeadAt: 2_000_000,
            snapshotHeadSeq: 2_000,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)

        // An older page large enough to push the context rows out of the window.
        const older = Array.from({ length: OLDER_LOAD_WINDOW_SIZE }, (_, index) => (
            makeAgentMessage({
                id: `older-${index}`,
                seq: index + 1,
                at: (index + 1) * 1_000
            })
        ))
        getMessages.mockResolvedValueOnce(beforeResponse(older, {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 1_000,
            nextBeforeSeq: 1
        }))
        await fetchOlderMessages(api, id)

        const state = getMessageWindowState(id)
        expect(state.messages.some((message) => message.id === 'ctx-newest')).toBe(false)
        expect(state.hasMoreNewer).toBe(true)

        // Forward loading must resume from what is retained, not from 1020.
        getMessages.mockResolvedValueOnce(afterResponse([], {
            epoch: 7,
            hasMore: true,
            nextAfterAt: 1_500_000,
            nextAfterSeq: 1_500,
            snapshotHeadAt: 2_000_000,
            snapshotHeadSeq: 2_000
        }))
        await fetchNewerMessages(api, id)
        const forwardCall = getMessages.mock.calls.at(-1)?.[1] as { afterSeq?: number }
        expect(forwardCall?.afterSeq).toBeLessThan(1_020)
    })

    it('keeps the session head when live updates trim the history window', async () => {
        const id = sessionId('context-forward-sse-trim')
        const target = makeAgentMessage({ id: 'target', seq: 800, at: 800_000 })
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 800_000,
            nextBeforeSeq: 800,
            snapshotHeadAt: 2_000_000,
            snapshotHeadSeq: 2_000,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

        // Enough live rows to overflow the window and force a prepend trim,
        // which used to replace the session head with the retained boundary.
        ingestIncomingMessages(id, Array.from({ length: 620 }, (_, index) => (
            makeAgentMessage({
                id: `live-${index}`,
                seq: 900 + index,
                at: (900 + index) * 1_000
            })
        )))

        // The real head is 2000, so a page that reports more remaining must
        // not be treated as caught up.
        // The trim leaves a retained boundary near seq 1498. A forward page
        // landing past that but short of the real head at 2000 is exactly
        // where a clobbered head would wrongly report caught-up.
        getMessages.mockResolvedValueOnce(afterResponse([], {
            epoch: 7,
            hasMore: true,
            nextAfterAt: 1_600_000,
            nextAfterSeq: 1_600,
            snapshotHeadAt: 2_000_000,
            snapshotHeadSeq: 2_000
        }))
        const outcome = await fetchNewerMessages(api, id)

        expect(outcome.kind).toBe('loaded')
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
    })

    it('follows the head the response reports when the session grew', async () => {
        const id = sessionId('context-forward-grown-head')
        const target = makeAgentMessage({ id: 'target', seq: 1_800, at: 1_800_000 })
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 1_800_000,
            nextBeforeSeq: 1_800,
            snapshotHeadAt: 2_000_000,
            snapshotHeadSeq: 2_000,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

        // The session grew past the head recorded at context load, and the
        // page says so. Reaching the old head must not end forward reading.
        getMessages.mockResolvedValueOnce(afterResponse([], {
            epoch: 7,
            hasMore: true,
            nextAfterAt: 2_000_000,
            nextAfterSeq: 2_000,
            snapshotHeadAt: 2_001_000,
            snapshotHeadSeq: 2_001
        }))
        const outcome = await fetchNewerMessages(api, id)

        expect(outcome.kind).toBe('loaded')
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
    })

    it('keeps the anchored row when a forward page would trim it away', async () => {
        const id = sessionId('context-forward-anchor-kept')
        const target = makeAgentMessage({ id: 'target', seq: 1, at: 1_000 })
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => contextResponse([
            target,
            ...Array.from({ length: 599 }, (_, index) => makeAgentMessage({
                id: `ctx-${index}`,
                seq: index + 2,
                at: (index + 2) * 1_000
            }))
        ], {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 1_000,
            nextBeforeSeq: 1,
            snapshotHeadAt: 9_000_000,
            snapshotHeadSeq: 9_000,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

        // A full page arrives while the reader sits on the oldest row.
        getMessages.mockResolvedValueOnce(afterResponse(
            Array.from({ length: 200 }, (_, index) => makeAgentMessage({
                id: `fwd-${index}`,
                seq: 1_000 + index,
                at: (1_000 + index) * 1_000
            })),
            {
                epoch: 7,
                hasMore: true,
                nextAfterAt: 1_199_000,
                nextAfterSeq: 1_199,
                snapshotHeadAt: 9_000_000,
                snapshotHeadSeq: 9_000
            }
        ))
        await fetchNewerMessages(api, id, { resolvePreserveMessageId: () => 'target' })

        // Without the guard the oldest rows are trimmed and the reader is
        // dropped somewhere else entirely.
        expect(getMessageWindowState(id).messages.some((m) => m.id === 'target')).toBe(true)
    })

    it('protects the row the reader moved to, not the one they started from', async () => {
        const id = sessionId('context-forward-anchor-moves')
        const target = makeAgentMessage({ id: 'target', seq: 1, at: 1_000 })
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => contextResponse([
            target,
            ...Array.from({ length: 599 }, (_, i) => makeAgentMessage({
                id: `ctx-${i}`, seq: i + 2, at: (i + 2) * 1_000
            }))
        ], {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 1_000,
            nextBeforeSeq: 1,
            snapshotHeadAt: 9_000_000,
            snapshotHeadSeq: 9_000,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

        // The reader starts at the bottom, then scrolls back to the oldest row
        // while the page is still in flight.
        let anchored = 'ctx-598'
        getMessages.mockImplementationOnce(async () => {
            anchored = 'target'
            return afterResponse(
                Array.from({ length: 200 }, (_, i) => makeAgentMessage({
                    id: `fwd-${i}`, seq: 1_000 + i, at: (1_000 + i) * 1_000
                })),
                {
                    epoch: 7,
                    hasMore: true,
                    nextAfterAt: 1_199_000,
                    nextAfterSeq: 1_199,
                    snapshotHeadAt: 9_000_000,
                    snapshotHeadSeq: 9_000
                }
            )
        })
        await fetchNewerMessages(api, id, { resolvePreserveMessageId: () => anchored })

        // A value captured at request time would have protected 'ctx-598' and
        // trimmed 'target' out from under the reader.
        expect(getMessageWindowState(id).messages.some((m) => m.id === 'target')).toBe(true)
    })

    it('drops the forward cursor when the window returns to the tail', async () => {
        const id = sessionId('context-forward-tail-return')
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const api = createApi(vi.fn(async () => latestResponse([])))
        api.getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)

        setMessageViewMode(id, 'tail')

        // Otherwise a later hit already inside the latest window would page
        // from the stale historical cursor and splice in disconnected rows.
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)
        expect(await fetchNewerMessages(api, id))
            .toEqual({ kind: 'stopped', reason: 'exhausted' })
    })

    it('seeds the forward cursor when older paging trims a search-locked window', async () => {
        const id = sessionId('context-forward-already-loaded')
        // A hit already inside the rendered window: loadMessageContext is
        // skipped, so there is no cursor, but the search lock is held.
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: Array.from({ length: 700 }, (_, i) => makeAgentMessage({
                id: `row-${i}`, seq: i + 100, at: (i + 100) * 1_000
            })),
            hasMore: true,
            oldestPositionAt: 100_000,
            oldestPositionSeq: 100,
            newestPositionAt: 799_000,
            newestPositionSeq: 799,
            epoch: 7,
            requiresLatestReset: false
        }))
        setMessageViewMode(id, 'history')
        setMessageWindowTargetLock(id, true)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)

        // Older paging prepends enough rows to push the newer end out.
        const getMessages = vi.fn().mockResolvedValueOnce(beforeResponse(
            Array.from({ length: 400 }, (_, i) => makeAgentMessage({
                id: `older-${i}`, seq: i + 1, at: (i + 1) * 100
            })),
            { epoch: 7, hasMore: true, nextBeforeAt: 100, nextBeforeSeq: 1 }
        ))
        await fetchOlderMessages(createApi(getMessages), id)

        // The trimmed-away newer rows must stay reachable by reading forward.
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
        setMessageWindowTargetLock(id, false)
    })

    it('refuses to page forward when there is nothing ahead', async () => {
        const id = sessionId('context-forward-exhausted')
        const getMessages = vi.fn()
        const api = createApi(getMessages)

        const outcome = await fetchNewerMessages(api, id)

        expect(outcome).toEqual({ kind: 'stopped', reason: 'exhausted' })
        expect(getMessages).not.toHaveBeenCalled()
    })

    it('restores the forward cursor from a persisted context window', () => {
        const id = sessionId('context-forward-persist')
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })],
            hasMore: false,
            oldestPositionAt: 40_000,
            oldestPositionSeq: 40,
            newestPositionAt: 100_000,
            newestPositionSeq: 100,
            contextNewestAt: 40_000,
            contextNewestSeq: 40,
            epoch: 7,
            requiresLatestReset: true
        }))

        // Reading forward survives the reload instead of dead-ending again.
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
    })

    it('does not resume forward loading for a legacy window with no context cursor', () => {
        const id = sessionId('context-forward-legacy')
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [makeAgentMessage({ id: 'cached', seq: 40, at: 40_000 })],
            hasMore: false,
            oldestPositionAt: 40_000,
            oldestPositionSeq: 40,
            newestPositionAt: 100_000,
            newestPositionSeq: 100,
            epoch: 7,
            requiresLatestReset: true
        }))

        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)
    })
})

describe('paging evicted newer rows back into ordinary history', () => {
    const TOTAL = 1_600
    const row = (seq: number) => makeAgentMessage({ id: `row-${seq}`, seq, at: seq * 1_000 })
    const range = (from: number, to: number) =>
        Array.from({ length: Math.max(0, to - from + 1) }, (_, index) => row(from + index))

    /** A hub holding rows 1..head that answers latest/before/after pages. */
    function createPagingApi(server: { head: number }) {
        const getMessages = vi.fn(async (_id: string, query: {
            beforeSeq?: number | null
            afterSeq?: number | null
            limit?: number
        }) => {
            const limit = query.limit ?? 200
            if (query.afterSeq != null) {
                const to = Math.min(server.head, query.afterSeq + limit)
                return afterResponse(range(query.afterSeq + 1, to), {
                    hasMore: to < server.head,
                    nextAfterAt: to * 1_000,
                    nextAfterSeq: to,
                    snapshotHeadAt: server.head * 1_000,
                    snapshotHeadSeq: server.head
                })
            }
            const to = query.beforeSeq != null ? query.beforeSeq - 1 : server.head
            const from = Math.max(1, to - limit + 1)
            const page = { hasMore: from > 1, nextBeforeAt: from * 1_000, nextBeforeSeq: from }
            return query.beforeSeq != null
                ? beforeResponse(range(from, to), { epoch: 0, ...page })
                : latestResponse(range(from, to), page)
        })
        return { api: createApi(getMessages), getMessages }
    }

    const seqs = (id: string) => getMessageWindowState(id).messages.map((message) => message.seq)

    async function openAndLoadOlder(id: string, pages: number, server = { head: TOTAL }) {
        const { api, getMessages } = createPagingApi(server)
        await syncTailMessages(api, id)
        for (let page = 0; page < pages; page += 1) {
            expect((await fetchOlderMessages(api, id)).kind).toBe('applied')
        }
        return { api, getMessages, server }
    }

    it.each([
        { window: 'full', pages: 3, retry: 'succeeds' },
        { window: 'full', pages: 3, retry: 'fails' },
        { window: 'full', pages: 3, retry: 'fails and another row follows' },
        { window: 'full', pages: 3, retry: 'succeeds', then: 'a queued prompt' },
        { window: 'full', pages: 3, retry: 'fails', then: 'a queued prompt' },
        { window: 'trimmed', pages: 7, retry: 'succeeds' },
        { window: 'trimmed', pages: 7, retry: 'fails' },
        { window: 'trimmed', pages: 7, retry: 'fails and another row follows' },
        { window: 'trimmed', pages: 7, retry: 'succeeds', then: 'a queued prompt' },
        { window: 'trimmed', pages: 7, retry: 'fails', then: 'a queued prompt' }
    ])('finds a live row that a $window window drops during a reset when the second request $retry (then: $then)', async ({ window, pages, retry, then }) => {
        const id = sessionId(`reset-live-row-${window}-${retry}-${then}`)
        const { api, getMessages, server } = await openAndLoadOlder(id, pages)
        setMessageViewMode(id, 'history')
        const page = { hasMore: true, nextBeforeAt: 1_401_000, nextBeforeSeq: 1_401 }
        getMessages.mockResolvedValueOnce(beforeResponse([], { ...page, epoch: 1 }))
        getMessages.mockImplementationOnce(async () => {
            // The hub answered before the row existed, so this page cannot carry it.
            server.head = TOTAL + 1
            ingestIncomingMessages(id, [row(TOTAL + 1)])
            if (then) ingestIncomingMessages(id, [makeUserMessage({
                id: 'later', localId: 'later-local', seq: TOTAL + 50, createdAt: (TOTAL + 50) * 1_000, invokedAt: null, scheduledAt: 9_000_000
            })])
            return latestResponse(range(1_401, TOTAL), page)
        })
        if (retry !== 'succeeds') getMessages.mockRejectedValueOnce(new Error('offline'))

        expect(await fetchOlderMessages(api, id)).toEqual({ kind: 'stopped', reason: 'epoch-reset' })
        if (retry === 'fails and another row follows') {
            server.head = TOTAL + 2
            ingestIncomingMessages(id, [row(TOTAL + 2)])
        }
        if (retry !== 'succeeds') await syncTailMessages(api, id)

        const transcript = seqs(id).filter((seq) => seq !== TOTAL + 50)
        expect(transcript.slice(-3)).toEqual(range(server.head - 2, server.head).map((message) => message.seq))
        expect(getMessageWindowState(id).isSyncingTail).toBe(false)
    })

    it.each(['a cursor sync', 'a gap recovery'])('finds a live row that a full window drops when %s is answered with a reset', async (kind) => {
        const id = sessionId(`reset-live-row-${kind}`)
        const { api, getMessages, server } = await openAndLoadOlder(id, 3)
        setMessageViewMode(id, 'history')
        if (kind === 'a gap recovery') getMessages.mockResolvedValueOnce(afterResponse([], {
            hasMore: false, nextAfterAt: TOTAL * 1_000, nextAfterSeq: TOTAL, snapshotHeadAt: TOTAL * 1_000, snapshotHeadSeq: TOTAL
        }))
        getMessages.mockImplementationOnce(async () => {
            server.head = TOTAL + 1
            ingestIncomingMessages(id, [row(TOTAL + 1)])
            const response = latestResponse(range(1_401, TOTAL), { hasMore: true, nextBeforeAt: 1_401_000, nextBeforeSeq: 1_401 })
            return { ...response, page: { ...response.page, reset: true } }
        })

        await (kind === 'a gap recovery' ? recoverWindowAfterGapResume(api, id) : syncTailMessages(api, id))
        await vi.waitFor(() => expect(getMessageWindowState(id).isSyncingTail).toBe(false))

        await vi.waitFor(() => expect(seqs(id).slice(-2)).toEqual([TOTAL, TOTAL + 1]))
    })

    it.each([1, 5])('shows %i live rows that a full window drops during a gap recovery', async (live) => {
        const id = sessionId(`gap-recovery-live-rows-${live}`)
        const { api, getMessages, server } = await openAndLoadOlder(id, 3)
        setMessageViewMode(id, 'history')
        getMessages.mockResolvedValueOnce(afterResponse([], {
            hasMore: false, nextAfterAt: TOTAL * 1_000, nextAfterSeq: TOTAL, snapshotHeadAt: TOTAL * 1_000, snapshotHeadSeq: TOTAL
        }))
        getMessages.mockImplementationOnce(async () => {
            // The hub answered before the rows existed, so this page cannot carry them.
            server.head = TOTAL + live
            ingestIncomingMessages(id, range(TOTAL + 1, server.head))
            return latestResponse(range(1_401, TOTAL), { hasMore: true, nextBeforeAt: 1_401_000, nextBeforeSeq: 1_401 })
        })
        const shown = seqs(id)
        await recoverWindowAfterGapResume(api, id)
        await vi.waitFor(() => expect(getMessageWindowState(id).isSyncingTail).toBe(false))
        expect(seqs(id)).toEqual(shown)

        setMessageViewMode(id, 'tail')
        await syncTailMessages(api, id, { ensureAfterCurrent: true })

        expect(seqs(id).slice(-live - 1)).toEqual(range(TOTAL, TOTAL + live).map((message) => message.seq))
    })

    it('marks the evicted newer rows reachable and keeps loading older pages', async () => {
        const id = sessionId('evicted-newer-flag')
        await openAndLoadOlder(id, 5)

        // 20 (cold tail) + 5 * 200 rows were loaded; the newest 220 were evicted.
        const state = getMessageWindowState(id)
        expect(seqs(id)).toEqual(range(581, 1_380).map((message) => message.seq))
        expect(state.hasMoreNewer).toBe(true)
        // The window no longer shows the tail, so it must not claim tail mode:
        // the UI reads tail + requiresLatestReset as "still syncing".
        expect(state.viewMode).toBe('history')
    })

    it('leaves the tail state alone while nothing is evicted', async () => {
        const id = sessionId('evicted-newer-none')
        await openAndLoadOlder(id, 3)

        const state = getMessageWindowState(id)
        expect(state.messages).toHaveLength(620)
        expect(state.hasMoreNewer).toBe(false)
        expect(state.requiresLatestReset).toBe(false)
        expect(state.viewMode).toBe('tail')
    })

    it('pages forward by position until the latest row is back, without holes', async () => {
        const id = sessionId('evicted-newer-forward')
        const { api, getMessages } = await openAndLoadOlder(id, 7)
        expect(seqs(id).at(-1)).toBe(980)

        await fetchNewerMessages(api, id)
        expect(getMessages.mock.calls.at(-1)?.[1]).toMatchObject({ afterAt: 980_000, afterSeq: 980 })
        expect(seqs(id).at(-1)).toBe(1_180)
        expect(getMessageWindowState(id).hasMore).toBe(true)

        await fetchNewerMessages(api, id)
        await fetchNewerMessages(api, id)
        expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')

        const loaded = seqs(id)
        expect(loaded).toEqual(range(loaded[0]!, TOTAL).map((message) => message.seq))
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)
    })

    it('does not show a live row right after an old context', async () => {
        const id = sessionId('live-row-after-context')
        const server = { head: TOTAL }
        const { api } = createPagingApi(server)
        await syncTailMessages(api, id)
        api.getMessageContext = vi.fn(async () => contextResponse(range(480, 520), {
            epoch: 0,
            hasMore: true,
            nextBeforeAt: 480_000,
            nextBeforeSeq: 480,
            snapshotHeadAt: TOTAL * 1_000,
            snapshotHeadSeq: TOTAL,
            targetMessageId: 'row-500'
        }))
        expect(await loadMessageContext(api, id, 'row-500')).toBe(true)

        server.head += 1
        ingestIncomingMessages(id, [row(server.head)])
        expect(seqs(id)).toEqual(range(480, 520).map((message) => message.seq))
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
    })

    it('keeps a live row reachable instead of splicing it across the gap', async () => {
        const id = sessionId('evicted-newer-live')
        const { api, server } = await openAndLoadOlder(id, 7)
        server.head = TOTAL + 1
        const tailRevision = getMessageWindowState(id).tailRevision
        ingestIncomingMessages(id, [row(TOTAL + 1)])

        expect(seqs(id)).not.toContain(TOTAL + 1)
        expect(getMessageWindowState(id).tailRevision).toBe(tailRevision + 1)

        for (let page = 0; page < 10 && getMessageWindowState(id).hasMoreNewer; page += 1) {
            await fetchNewerMessages(api, id)
        }
        const loaded = seqs(id)
        expect(loaded).toEqual(range(loaded[0]!, TOTAL + 1).map((message) => message.seq))
    })

    it('keeps a live row that lands while the last forward page is in flight', async () => {
        const id = sessionId('evicted-newer-live-in-flight')
        const { api, getMessages, server } = await openAndLoadOlder(id, 5)
        await fetchNewerMessages(api, id)
        expect(seqs(id).at(-1)).toBe(1_580)

        // The hub answered before the row existed, so this page cannot carry it.
        const page = afterResponse(range(1_581, TOTAL), {
            nextAfterAt: TOTAL * 1_000,
            nextAfterSeq: TOTAL,
            snapshotHeadAt: TOTAL * 1_000,
            snapshotHeadSeq: TOTAL
        })
        getMessages.mockImplementationOnce(async () => {
            ingestIncomingMessages(id, [row(TOTAL + 1)])
            return page
        })
        // This page says "no more", but the live row is already past it.
        server.head = TOTAL + 1
        expect((await fetchNewerMessages(api, id)).kind).toBe('loaded')
        expect(seqs(id).at(-1)).toBe(TOTAL)
        expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
        expect(seqs(id).at(-1)).toBe(TOTAL + 1)
    })

    it('keeps every loaded row when a live update edits one of them', async () => {
        const id = sessionId('live-edit-keeps-window')
        await openAndLoadOlder(id, 5)
        const before = getMessageWindowState(id)
        expect(before.messages).toHaveLength(OLDER_LOAD_WINDOW_SIZE)

        ingestIncomingMessages(id, [{ ...before.messages[10]!, contentRevision: 2 }])
        const after = getMessageWindowState(id)
        expect(after.messages[10]!.contentRevision).toBe(2)
        expect(seqs(id)).toEqual(before.messages.map((message) => message.seq))
    })

    it('leaves a new live row to forward paging instead of dropping the rows being read', async () => {
        const id = sessionId('live-row-keeps-window')
        const { api, server } = await openAndLoadOlder(id, 3)
        setMessageViewMode(id, 'history')
        const held = seqs(id)
        expect(held.length).toBeGreaterThan(HISTORY_WINDOW_SIZE)

        server.head = TOTAL + 1
        ingestIncomingMessages(id, [row(TOTAL + 1)])
        expect(seqs(id)).toEqual(held)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)

        await fetchNewerMessages(api, id)
        expect(seqs(id).at(-1)).toBe(TOTAL + 1)
    })

    it('keeps every loaded row when a prompt is queued while reading', async () => {
        const id = sessionId('queued-row-keeps-window')
        await openAndLoadOlder(id, 5)
        const held = seqs(id)
        ingestIncomingMessages(id, [makeUserMessage({
            id: 'queued', localId: 'queued-local', seq: TOTAL + 1, createdAt: (TOTAL + 1) * 1_000, invokedAt: null
        })])
        const state = getMessageWindowState(id)
        expect(state.messages.map((message) => message.id)).toContain('queued')
        expect(state.messages.filter((message) => message.id !== 'queued').map((message) => message.seq)).toEqual(held)
    })

    it('leaves no hole when a live row lands while an older page loads at the tail', async () => {
        const id = sessionId('older-load-live-row')
        const { api, getMessages, server } = await openAndLoadOlder(id, 2)
        const hub = getMessages.getMockImplementation()!
        getMessages.mockImplementationOnce(async (...args) => {
            const page = await hub(...args)
            server.head = TOTAL + 1
            ingestIncomingMessages(id, [row(TOTAL + 1)])
            return page
        })
        const oldest = seqs(id)[0]!
        expect((await fetchOlderMessages(api, id)).kind).toBe('applied')
        const loaded = seqs(id)
        expect(loaded[0]).toBeLessThan(oldest)
        expect(loaded).toEqual(range(loaded[0]!, loaded.at(-1)!).map((message) => message.seq))
    })

    it('discards an older page when returning to the tail moved the window boundary', async () => {
        const id = sessionId('older-load-return-to-tail')
        const { api, getMessages } = await openAndLoadOlder(id, 2)
        setMessageViewMode(id, 'history')
        const hub = getMessages.getMockImplementation()!
        getMessages.mockImplementationOnce(async (...args) => {
            const page = await hub(...args)
            setMessageViewMode(id, 'tail')
            return page
        })
        expect(await fetchOlderMessages(api, id)).toEqual({ kind: 'stopped', reason: 'invalidated' })
        expect(getMessageWindowState(id).isLoadingMore).toBe(false)

        await fetchOlderMessages(api, id)
        const loaded = seqs(id)
        expect(loaded).toEqual(range(loaded[0]!, TOTAL).map((message) => message.seq))
    })

    it('discards a forward page when a live update moved the window boundary', async () => {
        const id = sessionId('evicted-newer-boundary-moved')
        const { api, getMessages } = await openAndLoadOlder(id, 5)
        getMessages.mockImplementationOnce(async () => {
            // A row that belongs inside the full window pushes its newest row out.
            ingestIncomingMessages(id, [{ ...row(700), id: 'late-row', seq: TOTAL + 1 }])
            return afterResponse(range(1_381, 1_580), {
                hasMore: true,
                nextAfterAt: 1_580_000,
                nextAfterSeq: 1_580,
                snapshotHeadAt: TOTAL * 1_000,
                snapshotHeadSeq: TOTAL
            })
        })
        expect(await fetchNewerMessages(api, id)).toEqual({ kind: 'stopped', reason: 'invalidated' })

        await fetchNewerMessages(api, id)
        const loaded = seqs(id)
        expect(loaded).toEqual(range(loaded[0]!, loaded.at(-1)!).map((message) => message.seq))
    })

    describe('with rows the window keeps apart from the trimmed ones', () => {
        const outputRow = (seq: number, data: Record<string, unknown>) => ({
            ...row(seq),
            content: { role: 'agent', content: { type: 'output', data: { type: 'assistant', uuid: `row-${seq}`, ...data } } }
        } as DecryptedMessage)
        const mixedApi = (rowAt: (seq: number) => DecryptedMessage) => {
            const base = createPagingApi({ head: TOTAL })
            const original = base.getMessages.getMockImplementation()!
            base.getMessages.mockImplementation(async (sid, query) => {
                const response = await original(sid, query)
                return { ...response, messages: response.messages.map((message) => rowAt(message.seq!)) }
            })
            return base.api
        }
        // Agent runs (every tenth row below) and the pinned parent (row 300)
        // do not count: the window may hold them past its edge.
        const regularSeqs = (id: string) => seqs(id).map(Number).filter((seq) => seq % 10 !== 0)
        const missingRegular = (id: string) => {
            const held = new Set(seqs(id))
            const loaded = regularSeqs(id)
            return range(Math.min(...loaded), Math.max(...loaded))
                .map((message) => message.seq!)
                .filter((seq) => seq % 10 !== 0 && !held.has(seq))
        }

        it('pages from the trimmed edge in both directions past agent-run rows', async () => {
            const id = sessionId('evicted-newer-agent-runs')
            const api = mixedApi((seq) => seq % 10 === 0
                ? makeAgentRunMessage(`row-${seq}`, seq, seq * 1_000)
                : row(seq))
            await syncTailMessages(api, id)
            for (let page = 0; page < 7; page += 1) await fetchOlderMessages(api, id)
            expect(getMessageWindowState(id).hasMoreNewer).toBe(true)

            for (let page = 0; page < 20 && getMessageWindowState(id).hasMoreNewer; page += 1) {
                await fetchNewerMessages(api, id)
            }
            expect(getMessageWindowState(id).hasMoreNewer).toBe(false)
            expect(seqs(id).at(-1)).toBe(TOTAL)
            expect(missingRegular(id)).toEqual([])

            // The rows trimmed from the old end on the way down come back too.
            const edge = Math.min(...regularSeqs(id))
            await fetchOlderMessages(api, id)
            expect(Math.min(...regularSeqs(id))).toBeLessThan(edge)
            expect(missingRegular(id)).toEqual([])
        })

        it('leaves the older cursor alone when only agent-run rows are trimmed', async () => {
            const id = sessionId('agent-run-only-trim')
            const last = TOTAL + 400
            const base = createPagingApi({ head: last + 10 })
            const original = base.getMessages.getMockImplementation()!
            // Every second row, and the last ten, so the run budget overflows
            // on a page that brings no regular row.
            const isRun = (seq: number) => seq % 2 === 0 || seq > last
            base.getMessages.mockImplementation(async (sid, query) => {
                const response = await original(sid, query)
                return {
                    ...response,
                    messages: response.messages.map((message) => isRun(message.seq!)
                        ? makeAgentRunMessage(message.id, message.seq!, message.createdAt)
                        : message)
                }
            })
            const regular = () => seqs(id).map(Number).filter((seq) => !isRun(seq))
            await syncTailMessages(base.api, id)
            while (getMessageWindowState(id).hasMore) await fetchOlderMessages(base.api, id)
            while (getMessageWindowState(id).hasMoreNewer) await fetchNewerMessages(base.api, id)
            const edge = regular()[0]!
            expect(edge).toBeGreaterThan(200)

            const seen = new Set(regular())
            while (getMessageWindowState(id).hasMore) {
                await fetchOlderMessages(base.api, id)
                regular().forEach((seq) => seen.add(seq))
            }
            expect(range(1, edge).map((message) => message.seq!).filter((seq) => !isRun(seq) && !seen.has(seq))).toEqual([])
        })

        it('does not offer older history after trimming only agent-run rows of a session watched from its start', async () => {
            const id = sessionId('agent-run-only-trim-live')
            await syncTailMessages(createPagingApi({ head: 0 }).api, id)
            for (const message of range(1, 850)) {
                ingestIncomingMessages(id, [message.seq! <= 20
                    ? message
                    : makeAgentRunMessage(message.id, message.seq!, message.createdAt)])
            }
            expect(getMessageWindowState(id).messages.length).toBeLessThan(850)
            expect(getMessageWindowState(id).hasMore).toBe(false)
        })

        it('pages older from the trimmed edge, not from a pinned subagent parent', async () => {
            const id = sessionId('forward-trim-pinned-parent')
            const api = mixedApi((seq) => seq === 300
                ? outputRow(seq, { message: { role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_agent', name: 'Agent', input: { prompt: 'work' } }] } })
                : seq > 300 && seq % 10 === 0
                    ? outputRow(seq, { isSidechain: true, parentToolUseId: 'toolu_agent', message: { role: 'assistant', content: [{ type: 'text', text: `step ${seq}` }] } })
                    : row(seq))
            await syncTailMessages(api, id)
            for (let page = 0; page < 7; page += 1) await fetchOlderMessages(api, id)
            for (let page = 0; page < 20 && getMessageWindowState(id).hasMoreNewer; page += 1) {
                await fetchNewerMessages(api, id)
            }
            const edge = Math.min(...regularSeqs(id))
            await fetchOlderMessages(api, id)
            expect(Math.min(...regularSeqs(id))).toBeLessThan(edge)
            expect(missingRegular(id)).toEqual([])
        })
    })

    describe('a consumed prompt behind the forward gap', () => {
        const prompt = () => makeUserMessage({
            id: 'prompt',
            localId: 'prompt-local',
            seq: 1_601,
            createdAt: 1_601_000,
            invokedAt: null,
            status: 'queued'
        })
        const promptEcho: DecryptedMessage = { ...prompt(), invokedAt: 1_601_000, status: 'sent' }
        const forwardPage = () => afterResponse([...range(1_381, TOTAL), promptEcho], {
            epoch: 0,
            hasMore: false,
            nextAfterAt: 1_601_000,
            nextAfterSeq: 1_601,
            snapshotHeadAt: 1_601_000,
            snapshotHeadSeq: 1_601
        })
        const heldSeqs = (id: string) => getMessageWindowState(id).messages.map((message) => message.seq)

        it('leaves a consumed prompt to forward paging behind a history gap', async () => {
            const id = sessionId('consumed-prompt-gap')
            const { api, getMessages } = await openAndLoadOlder(id, 5)
            ingestIncomingMessages(id, [prompt()])
            expect(getMessageWindowState(id).messages.map((message) => message.id)).toContain('prompt')

            markMessagesConsumed(id, ['prompt-local'], 1_601_000)

            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).not.toContain('prompt')
            expect(heldSeqs(id)).toEqual(range(581, 1_380).map((message) => message.seq))
            expect(state.hasMoreNewer).toBe(true)

            // Forward paging brings the prompt back at its timeline position.
            getMessages.mockResolvedValueOnce(forwardPage())
            expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
            expect(getMessageWindowState(id).messages.map((message) => message.id)).toContain('prompt')
        })

        it('leaves the invoked echo of a held prompt to forward paging', async () => {
            const id = sessionId('consumed-prompt-echo-gap')
            // A context window small enough that the echo would not be
            // trimmed away: only the rule can keep it out of the window.
            const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
            const getMessages = vi.fn()
            const api = createApi(getMessages)
            api.getMessageContext = vi.fn(async () => contextResponse([target], {
                epoch: 7,
                hasMore: false,
                nextBeforeAt: 40_000,
                nextBeforeSeq: 40,
                snapshotHeadAt: 100_000,
                snapshotHeadSeq: 100,
                targetMessageId: 'target'
            }))
            await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)
            ingestIncomingMessages(id, [prompt()])
            const tailRevision = getMessageWindowState(id).tailRevision

            // The consumed event was missed; the echo arrives while the held
            // row is still queued.
            ingestIncomingMessages(id, [promptEcho])

            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).not.toContain('prompt')
            expect(heldSeqs(id)).toEqual([40])
            expect(state.hasMoreNewer).toBe(true)
            expect(state.tailRevision).toBe(tailRevision + 1)

            getMessages.mockResolvedValueOnce(afterResponse([promptEcho], {
                epoch: 7,
                hasMore: false,
                nextAfterAt: 1_601_000,
                nextAfterSeq: 1_601,
                snapshotHeadAt: 1_601_000,
                snapshotHeadSeq: 1_601
            }))
            expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
            expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['target', 'prompt'])
        })

        it('does not report caught up when a prompt is consumed during a forward page', async () => {
            const id = sessionId('consumed-prompt-page-in-flight')
            const { api, getMessages } = await openAndLoadOlder(id, 5)
            ingestIncomingMessages(id, [prompt()])
            const page = deferred<MessagesResponse>()
            getMessages.mockImplementationOnce(async () => await page.promise)

            const loading = fetchNewerMessages(api, id)
            await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(7))
            markMessagesConsumed(id, ['prompt-local'], 1_601_000)
            // The hub answered before the prompt was consumed: nothing newer.
            page.resolve(afterResponse([], {
                epoch: 0,
                hasMore: false,
                nextAfterAt: 1_380_000,
                nextAfterSeq: 1_380,
                snapshotHeadAt: 1_600_000,
                snapshotHeadSeq: 1_600
            }))

            expect((await loading).kind).toBe('loaded')
            expect(getMessageWindowState(id).hasMoreNewer).toBe(true)

            getMessages.mockResolvedValueOnce(forwardPage())
            expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
            expect(getMessageWindowState(id).messages.map((message) => message.id)).toContain('prompt')
        })

        it('leaves a consumed optimistic prompt that has no seq yet', async () => {
            const id = sessionId('consumed-optimistic-gap')
            await openAndLoadOlder(id, 5)
            ingestIncomingMessages(id, [makeUserMessage({
                id: 'prompt-local',
                localId: 'prompt-local',
                seq: null,
                createdAt: 1_601_000,
                invokedAt: null,
                status: 'queued'
            })])
            expect(getMessageWindowState(id).messages.map((message) => message.id)).toContain('prompt-local')

            markMessagesConsumed(id, ['prompt-local'], 1_601_000)

            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).not.toContain('prompt-local')
            expect(state.hasMoreNewer).toBe(true)
        })

        it('keeps a consumed prompt in a window without a forward gap', async () => {
            const id = sessionId('consumed-prompt-no-gap')
            await openAndLoadOlder(id, 0)
            ingestIncomingMessages(id, [prompt()])

            markMessagesConsumed(id, ['prompt-local'], 1_601_000)

            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).toContain('prompt')
            expect(state.messages.at(-1)?.status).toBe('sent')
            expect(state.messages.at(-1)?.invokedAt).toBe(1_601_000)
        })

        it('restores the steered badge when a late ack follows rest consumption', async () => {
            const id = sessionId('steered-ack-forward-page')
            const { api, getMessages } = await openAndLoadOlder(id, 5)
            ingestIncomingMessages(id, [prompt()])

            // The REST readback consumes the prompt without the live `steered`
            // marker, which evicts it behind the forward gap.
            markMessagesConsumed(id, ['prompt-local'], 1_601_000)
            expect(getMessageWindowState(id).messages.map((message) => message.id)).not.toContain('prompt')

            // A later `messages-consumed` ack carries the marker; the prompt is
            // not loaded anymore, so the ack has to be remembered.
            markMessagesConsumed(id, ['prompt-local'], 1_601_000, true)

            getMessages.mockResolvedValueOnce(forwardPage())
            expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')

            const caught = getMessageWindowState(id)
            expect(caught.messages.map((message) => message.id)).toContain('prompt')
            expect(caught.messages.find((message) => message.id === 'prompt')?.steered).toBe(true)
        })

        it('applies the steered ack to a prompt a context jump restores', async () => {
            const id = sessionId('steered-ack-context-jump')
            const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
            const getMessages = vi.fn()
            const api = createApi(getMessages)
            api.getMessageContext = vi.fn(async () => contextResponse([target], {
                epoch: 7,
                hasMore: false,
                nextBeforeAt: 40_000,
                nextBeforeSeq: 40,
                snapshotHeadAt: 100_000,
                snapshotHeadSeq: 100,
                targetMessageId: 'target'
            }))
            await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)
            ingestIncomingMessages(id, [prompt()])
            markMessagesConsumed(id, ['prompt-local'], 1_601_000)
            markMessagesConsumed(id, ['prompt-local'], 1_601_000, true)

            api.getMessageContext = vi.fn(async () => contextResponse([target, prompt()], {
                epoch: 7,
                hasMore: false,
                nextBeforeAt: 40_000,
                nextBeforeSeq: 40,
                snapshotHeadAt: 100_000,
                snapshotHeadSeq: 100,
                targetMessageId: 'target'
            }))
            await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).toEqual(['target'])
            expect(state.hasMoreNewer).toBe(true)

            getMessages.mockResolvedValueOnce(afterResponse([promptEcho], {
                epoch: 7,
                hasMore: false,
                nextAfterAt: 1_601_000,
                nextAfterSeq: 1_601,
                snapshotHeadAt: 1_601_000,
                snapshotHeadSeq: 1_601
            }))
            expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
            const caught = getMessageWindowState(id)
            expect(caught.messages.find((message) => message.localId === 'prompt-local')?.steered).toBe(true)
        })

        it('stamps a buffered prompt when the steered ack lands mid-page', async () => {
            const id = sessionId('steered-ack-buffered')
            const { api, getMessages } = await openAndLoadOlder(id, 5)
            ingestIncomingMessages(id, [prompt()])
            const page = deferred<MessagesResponse>()
            getMessages.mockImplementationOnce(async () => await page.promise)
            const loading = fetchNewerMessages(api, id)
            await vi.waitFor(() => expect(getMessageWindowState(id).isLoadingMore).toBe(true))

            markMessagesConsumed(id, ['prompt-local'], 1_601_000)
            markMessagesConsumed(id, ['prompt-local'], 1_601_000, true)
            page.resolve(afterResponse([promptEcho], {
                epoch: 0,
                hasMore: false,
                nextAfterAt: 1_601_000,
                nextAfterSeq: 1_601,
                snapshotHeadAt: 1_601_000,
                snapshotHeadSeq: 1_601
            }))
            await loading

            const state = getMessageWindowState(id)
            const restored = state.messages.filter((message) => message.id === 'prompt')
            expect(restored).toHaveLength(1)
            expect(restored[0]?.steered).toBe(true)
            expect(state.messages.at(-1)?.id).toBe('prompt')
        })

        it('drops a remembered steered ack when the window resets', async () => {
            const id = sessionId('steered-ack-window-reset')
            const { api, getMessages } = await openAndLoadOlder(id, 5)
            ingestIncomingMessages(id, [prompt()])

            markMessagesConsumed(id, ['prompt-local'], 1_601_000)
            markMessagesConsumed(id, ['prompt-local'], 1_601_000, true)

            // The remembered ack is live while no reset happened.
            getMessages.mockResolvedValueOnce(forwardPage())
            expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
            expect(getMessageWindowState(id).messages.find((message) => message.id === 'prompt')?.steered).toBe(true)

            // A rewind/invalidation resets the window and drops the ack.
            invalidateMessageWindow(id)
            getMessages.mockResolvedValueOnce(latestResponse([...range(1, TOTAL), promptEcho], { epoch: 0 }))
            await syncTailMessages(api, id)

            const state = getMessageWindowState(id)
            expect(state.messages.find((message) => message.id === 'prompt')).toBeDefined()
            expect(state.messages.find((message) => message.id === 'prompt')?.steered).not.toBe(true)
        })

        it('keeps an edit of a prompt that is still queued', async () => {
            const id = sessionId('queued-edit-gap')
            await openAndLoadOlder(id, 5)
            ingestIncomingMessages(id, [prompt()])
            ingestIncomingMessages(id, [{
                ...prompt(),
                content: { role: 'user', content: { type: 'text', text: 'edited prompt' } },
                originalText: 'edited prompt'
            }])

            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).toContain('prompt')
            expect(state.messages.find((message) => message.id === 'prompt')?.originalText).toBe('edited prompt')
            expect(state.hasMoreNewer).toBe(true)
        })
    })

    describe('a consumed prompt and a late response', () => {
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const prompt = () => makeUserMessage({
            id: 'prompt',
            localId: 'prompt-local',
            seq: 1_601,
            createdAt: 1_601_000,
            invokedAt: null,
            status: 'queued'
        })
        const promptEcho: DecryptedMessage = { ...prompt(), invokedAt: 1_601_000, status: 'sent' }
        const optimisticPrompt = () => makeUserMessage({
            id: 'prompt-local',
            localId: 'prompt-local',
            seq: null,
            createdAt: 1_601_000,
            invokedAt: null,
            status: 'queued'
        })
        const forwardPage = () => afterResponse([promptEcho], {
            epoch: 7,
            hasMore: false,
            nextAfterAt: 1_601_000,
            nextAfterSeq: 1_601,
            snapshotHeadAt: 1_601_000,
            snapshotHeadSeq: 1_601
        })

        /** A context window with a forward gap; the head sits 60 rows above it. */
        const gapContext = (extra: DecryptedMessage[]) => contextResponse([target, ...extra], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        })

        /** A gap window whose held prompt waits past the forward cursor. */
        async function openGapWindowWithHeldPrompt(id: string, getMessages: ApiClient['getMessages']) {
            const api = createApi(getMessages)
            api.getMessageContext = vi.fn(async () => gapContext([]))
            await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)
            expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
            ingestIncomingMessages(id, [prompt()])
            expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['target', 'prompt'])
            return api
        }

        it('does not bring a consumed prompt back as queued with a stale context response', async () => {
            const id = sessionId('consumed-prompt-stale-context')
            const getMessages = vi.fn()
            const api = await openGapWindowWithHeldPrompt(id, getMessages)

            const stale = deferred<MessageContextResponse>()
            api.getMessageContext = vi.fn(async () => await stale.promise)
            const loading = loadMessageContext(api, id, 'target')
            await vi.waitFor(() => expect(getMessageWindowState(id).isLoadingMore).toBe(true))
            markMessagesConsumed(id, ['prompt-local'], 1_601_000)
            expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['target'])

            // The response was requested before the consumption and still
            // lists the prompt as queued; the remembered invoked version takes
            // its place and the forward gap keeps it out of the window.
            stale.resolve(gapContext([prompt()]))
            expect(await loading).toBe(true)
            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).toEqual(['target'])
            expect(state.messages.some((message) => message.status === 'queued')).toBe(false)
            expect(state.hasMoreNewer).toBe(true)

            // The next forward page, requested after the consumption, brings
            // the invoked prompt back at its timeline position.
            getMessages.mockResolvedValueOnce(forwardPage())
            expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
            const caught = getMessageWindowState(id)
            expect(caught.messages.map((message) => message.id)).toEqual(['target', 'prompt'])
            expect(caught.messages.at(-1)?.invokedAt).toBe(1_601_000)
            expect(caught.hasMoreNewer).toBe(false)
        })

        it('does not bring a consumed prompt back as queued when its echo arrived over SSE', async () => {
            const id = sessionId('consumed-prompt-echo-stale-context')
            const getMessages = vi.fn()
            const api = await openGapWindowWithHeldPrompt(id, getMessages)

            const stale = deferred<MessageContextResponse>()
            api.getMessageContext = vi.fn(async () => await stale.promise)
            const loading = loadMessageContext(api, id, 'target')
            await vi.waitFor(() => expect(getMessageWindowState(id).isLoadingMore).toBe(true))

            // The consumed event was missed; the invoked echo arrives while
            // the context request is still in flight.
            ingestIncomingMessages(id, [promptEcho])
            expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['target'])

            stale.resolve(gapContext([prompt()]))
            expect(await loading).toBe(true)
            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).toEqual(['target'])
            expect(state.messages.some((message) => message.status === 'queued')).toBe(false)
            expect(state.hasMoreNewer).toBe(true)

            getMessages.mockResolvedValueOnce(forwardPage())
            expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
            const caught = getMessageWindowState(id)
            expect(caught.messages.map((message) => message.id)).toEqual(['target', 'prompt'])
            expect(caught.messages.at(-1)?.invokedAt).toBe(1_601_000)
        })

        it('ends a latest-page replacement with exactly one invoked copy of the consumed prompt', async () => {
            const id = sessionId('consumed-prompt-latest-page')
            const getMessages = vi.fn()
            const api = await openGapWindowWithHeldPrompt(id, getMessages)

            // The return to the tail replaces the context window.
            const latest = deferred<MessagesResponse>()
            getMessages.mockImplementationOnce(async () => await latest.promise)
            setMessageViewMode(id, 'tail')
            const syncing = syncTailMessages(api, id)
            await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(1))
            markMessagesConsumed(id, ['prompt-local'], 1_601_000)

            latest.resolve(latestResponse([target, prompt()], { epoch: 7 }))
            await syncing
            const state = getMessageWindowState(id)
            const copies = state.messages.filter((message) => message.id === 'prompt' || message.localId === 'prompt-local')
            expect(copies).toHaveLength(1)
            expect(copies[0]?.invokedAt).toBe(1_601_000)
            expect(state.messages.some((message) => message.status === 'queued')).toBe(false)
        })

        it('does not queue a consumed prompt again when a context load still lists it as queued', async () => {
            const id = sessionId('consumed-prompt-authoritative-context')
            const getMessages = vi.fn()
            const api = await openGapWindowWithHeldPrompt(id, getMessages)
            markMessagesConsumed(id, ['prompt-local'], 1_601_000)
            expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['target'])

            // The recorded ack keeps the prompt from returning as queued.
            api.getMessageContext = vi.fn(async () => gapContext([prompt()]))
            await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)
            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).toEqual(['target'])
            expect(state.messages.some((message) => message.status === 'queued')).toBe(false)
            expect(state.hasMoreNewer).toBe(true)

            getMessages.mockResolvedValueOnce(forwardPage())
            expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
            const caught = getMessageWindowState(id)
            expect(caught.messages.find((message) => message.id === 'prompt')?.invokedAt).toBe(1_601_000)
        })

        it('matches a consumed optimistic prompt through its localId when the response uses the server id', async () => {
            const id = sessionId('consumed-prompt-localid-match')
            const getMessages = vi.fn()
            const api = createApi(getMessages)
            api.getMessageContext = vi.fn(async () => gapContext([]))
            await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)
            ingestIncomingMessages(id, [optimisticPrompt()])
            expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['target', 'prompt-local'])

            const stale = deferred<MessageContextResponse>()
            api.getMessageContext = vi.fn(async () => await stale.promise)
            const loading = loadMessageContext(api, id, 'target')
            await vi.waitFor(() => expect(getMessageWindowState(id).isLoadingMore).toBe(true))
            markMessagesConsumed(id, ['prompt-local'], 1_601_000)

            // The queued copy in the response carries the server id; only the
            // localId matches the remembered optimistic row. Without the
            // match the queued copy would stay in the window.
            stale.resolve(gapContext([prompt()]))
            expect(await loading).toBe(true)
            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).toEqual(['target'])
            expect(state.messages.some((message) => message.status === 'queued')).toBe(false)
            expect(state.hasMoreNewer).toBe(true)
        })
    })

    it('checks for rows missed during a disconnect once a locked window has caught up', async () => {
        const id = sessionId('locked-window-missed-rows')
        const { api, server } = await openAndLoadOlder(id, 0)
        api.getMessageContext = vi.fn(async () => contextResponse(range(TOTAL - 20, TOTAL), {
            epoch: 0,
            hasMore: true,
            nextBeforeAt: (TOTAL - 20) * 1_000,
            nextBeforeSeq: TOTAL - 20,
            snapshotHeadAt: TOTAL * 1_000,
            snapshotHeadSeq: TOTAL,
            targetMessageId: `row-${TOTAL}`
        }))
        expect(await loadMessageContext(api, id, `row-${TOTAL}`)).toBe(true)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)
        setMessageWindowTargetLock(id, true)

        // Ten rows arrive while the client is offline; the lock skips the sync.
        server.head = TOTAL + 10
        await recoverWindowAfterGapResume(api, id)
        server.head = TOTAL + 11
        ingestIncomingMessages(id, [row(TOTAL + 11)])
        expect(seqs(id).at(-1)).toBe(TOTAL)

        expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
        const loaded = seqs(id)
        expect(loaded).toEqual(range(loaded[0]!, TOTAL + 11).map((message) => message.seq))
    })

    it('does not catch up a locked window when a reconnect is missed during a forward page', async () => {
        const id = sessionId('locked-window-forward-reconnect')
        const { api, getMessages } = await openAndLoadOlder(id, 5)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
        setMessageWindowTargetLock(id, true)
        const page = deferred<MessagesResponse>()
        getMessages.mockImplementationOnce(async () => await page.promise)

        const loading = fetchNewerMessages(api, id)
        await vi.waitFor(() => expect(getMessages).toHaveBeenCalledTimes(7))
        // The hub skipped a sync while this page was in flight.
        await syncTailMessages(api, id)
        page.resolve(afterResponse(range(1_381, 1_400), {
            hasMore: false,
            nextAfterAt: 1_400_000,
            nextAfterSeq: 1_400,
            snapshotHeadAt: 1_400_000,
            snapshotHeadSeq: 1_400
        }))

        expect((await loading).kind).toBe('loaded')
        expect(seqs(id).slice(-20)).toEqual(range(1_381, 1_400).map((message) => message.seq))
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)

        // A request that starts after the missed reconnect reaches the head.
        expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
        expect(getMessages.mock.calls.at(-1)?.[1]).toMatchObject({ afterAt: 1_400_000, afterSeq: 1_400 })
        expect(seqs(id).at(-1)).toBe(TOTAL)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)
    })

    it('keeps forward paging open when a reconnect is missed during a context request', async () => {
        const id = sessionId('locked-window-context-reconnect')
        const context = deferred<MessageContextResponse>()
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => await context.promise)
        setMessageWindowTargetLock(id, true)

        const loading = loadMessageContext(api, id, 'row-500')
        await vi.waitFor(() => expect(api.getMessageContext).toHaveBeenCalledWith(id, 'row-500'))
        await syncTailMessages(api, id)
        context.resolve(contextResponse(range(480, 520), {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 480_000,
            nextBeforeSeq: 480,
            snapshotHeadAt: 520_000,
            snapshotHeadSeq: 520,
            targetMessageId: 'row-500'
        }))

        expect(await loading).toBe(true)
        expect(seqs(id).at(-1)).toBe(520)
        // The context ends at the head of its own response, but the reconnect
        // happened while it was in flight, so it is not caught up.
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)

        getMessages.mockResolvedValueOnce(afterResponse([row(521)], {
            epoch: 7,
            hasMore: false,
            nextAfterAt: 521_000,
            nextAfterSeq: 521,
            snapshotHeadAt: 521_000,
            snapshotHeadSeq: 521
        }))
        expect(await fetchNewerMessages(api, id)).toEqual({ kind: 'caught-up', added: 1 })
        expect(getMessages.mock.calls[0]?.[1]).toMatchObject({ afterAt: 520_000, afterSeq: 520 })
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)
    })

    it('does not keep paging when the missed reconnect came before the request', async () => {
        const id = sessionId('locked-window-notify-before-request')
        const { api, getMessages } = await openAndLoadOlder(id, 5)
        setMessageWindowTargetLock(id, true)
        await syncTailMessages(api, id)

        getMessages.mockResolvedValueOnce(afterResponse(range(1_381, 1_400), {
            hasMore: false,
            nextAfterAt: 1_400_000,
            nextAfterSeq: 1_400,
            snapshotHeadAt: 1_400_000,
            snapshotHeadSeq: 1_400
        }))
        expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
        expect(seqs(id).slice(-20)).toEqual(range(1_381, 1_400).map((message) => message.seq))
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)

        expect(await fetchNewerMessages(api, id)).toEqual({ kind: 'stopped', reason: 'exhausted' })
        expect(getMessages).toHaveBeenCalledTimes(7)
    })

    it('knows about a live row that a trimmed window skipped while a context was loading', async () => {
        const id = sessionId('context-live-in-flight')
        const { api } = await openAndLoadOlder(id, 7)
        api.getMessageContext = vi.fn(async () => {
            ingestIncomingMessages(id, [row(TOTAL + 1)])
            return contextResponse(range(TOTAL - 20, TOTAL), {
                epoch: 0,
                hasMore: true,
                nextBeforeAt: (TOTAL - 20) * 1_000,
                nextBeforeSeq: TOTAL - 20,
                snapshotHeadAt: TOTAL * 1_000,
                snapshotHeadSeq: TOTAL,
                targetMessageId: `row-${TOTAL}`
            })
        })
        expect(await loadMessageContext(api, id, `row-${TOTAL}`)).toBe(true)
        expect(seqs(id).at(-1)).toBe(TOTAL)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
    })

    it('does not resurrect a consumed prompt deleted by a rewind on epoch change', async () => {
        const id = sessionId('rewind-deletes-consumed-prompt')
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const prompt = () => makeUserMessage({
            id: 'prompt',
            localId: 'prompt-local',
            seq: 1_601,
            createdAt: 1_601_000,
            invokedAt: null,
            status: 'queued'
        })
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)
        ingestIncomingMessages(id, [prompt()])
        markMessagesConsumed(id, ['prompt-local'], 1_601_000, true)
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['target'])

        // Missed rewind: server moved to a new epoch and the prompt is gone.
        getMessages.mockResolvedValueOnce(latestResponse([target], { epoch: 8 }))
        await syncTailMessages(api, id)

        const state = getMessageWindowState(id)
        expect(state.messages.map((message) => message.id)).toEqual(['target'])
        expect(state.messages.some((message) => message.localId === 'prompt-local')).toBe(false)
    })

    it('withholds a live row that arrives after a missed reconnect during a context load', async () => {
        const id = sessionId('context-missed-reconnect-live-row')
        const context = deferred<MessageContextResponse>()
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => await context.promise)
        setMessageWindowTargetLock(id, true)

        const loading = loadMessageContext(api, id, 'row-500')
        await vi.waitFor(() => expect(api.getMessageContext).toHaveBeenCalledWith(id, 'row-500'))
        await syncTailMessages(api, id)

        // A newer live row arrives while the context request is still in flight.
        ingestIncomingMessages(id, [makeAgentMessage({ id: 'row-521', seq: 521, at: 521_000 })])

        context.resolve(contextResponse(range(480, 520), {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 480_000,
            nextBeforeSeq: 480,
            snapshotHeadAt: 520_000,
            snapshotHeadSeq: 520,
            targetMessageId: 'row-500'
        }))

        expect(await loading).toBe(true)
        const state = getMessageWindowState(id)
        expect(state.hasMoreNewer).toBe(true)
        expect(state.messages.map((message) => message.id)).not.toContain('row-521')

        getMessages.mockResolvedValueOnce(afterResponse([makeAgentMessage({ id: 'row-521', seq: 521, at: 521_000 })], {
            epoch: 7,
            hasMore: false,
            nextAfterAt: 521_000,
            nextAfterSeq: 521,
            snapshotHeadAt: 521_000,
            snapshotHeadSeq: 521
        }))
        expect(await fetchNewerMessages(api, id)).toEqual({ kind: 'caught-up', added: 1 })
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toContain('row-521')
    })

    it('keeps a live row that arrived past the gap during a context load (one request)', async () => {
        const id = sessionId('context-reload-withheld-live-row')
        const first = deferred<MessageContextResponse>()
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn()
            .mockResolvedValueOnce(contextResponse(range(480, 520), {
                epoch: 7,
                hasMore: true,
                nextBeforeAt: 480_000,
                nextBeforeSeq: 480,
                snapshotHeadAt: 521_000,
                snapshotHeadSeq: 521,
                targetMessageId: 'row-500'
            }))
            .mockImplementationOnce(async () => await first.promise)

        await expect(loadMessageContext(api, id, 'row-500')).resolves.toBe(true)

        const loading = loadMessageContext(api, id, 'row-500')
        await vi.waitFor(() => expect(api.getMessageContext).toHaveBeenCalledTimes(2))
        ingestIncomingMessages(id, [makeAgentMessage({ id: 'row-521', seq: 521, at: 521_000, invokedAt: 521_999 })])

        // The response snapshot is stale; the live row must win.
        first.resolve(contextResponse([
            ...range(480, 520),
            makeAgentMessage({ id: 'row-521', seq: 521, at: 521_000, invokedAt: 521_000 })
        ], {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 480_000,
            nextBeforeSeq: 480,
            snapshotHeadAt: 521_000,
            snapshotHeadSeq: 521,
            targetMessageId: 'row-500'
        }))

        expect(await loading).toBe(true)
        expect(api.getMessageContext).toHaveBeenCalledTimes(2)
        const row = getMessageWindowState(id).messages.find((message) => message.id === 'row-521')
        expect(row?.invokedAt).toBe(521_999)
    })

    it('does not apply a cancelled context response over a live row that arrived during the request', async () => {
        const id = sessionId('context-reload-cancelled')
        const first = deferred<MessageContextResponse>()
        let current = true
        const api = createApi(vi.fn())
        api.getMessageContext = vi.fn()
            .mockResolvedValueOnce(contextResponse(range(480, 520), {
                epoch: 7, hasMore: true, nextBeforeAt: 480_000, nextBeforeSeq: 480,
                snapshotHeadAt: 521_000, snapshotHeadSeq: 521, targetMessageId: 'row-500'
            }))
            .mockImplementationOnce(async () => await first.promise)

        await expect(loadMessageContext(api, id, 'row-500')).resolves.toBe(true)

        const loading = loadMessageContext(api, id, 'row-500', { isCurrent: () => current })
        await vi.waitFor(() => expect(api.getMessageContext).toHaveBeenCalledTimes(2))
        current = false
        ingestIncomingMessages(id, [makeAgentMessage({ id: 'row-521', seq: 521, at: 521_000, invokedAt: 521_999 })])

        first.resolve(contextResponse([
            ...range(480, 520),
            makeAgentMessage({ id: 'row-521', seq: 521, at: 521_000, invokedAt: 521_000 })
        ], {
            epoch: 7, hasMore: true, nextBeforeAt: 480_000, nextBeforeSeq: 480,
            snapshotHeadAt: 521_000, snapshotHeadSeq: 521, targetMessageId: 'row-500'
        }))

        expect(await loading).toBe(false)
        expect(api.getMessageContext).toHaveBeenCalledTimes(2)
        // The cancelled stale response must not overwrite the live row.
        const row = getMessageWindowState(id).messages.find((message) => message.id === 'row-521')
        expect(row?.invokedAt).not.toBe(521_000)
    })

    it('keeps a steered badge when the ack moves a held prompt out of the window', async () => {
        const id = sessionId('steered-ack-held-prompt-navigation')
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const prompt = () => makeUserMessage({
            id: 'prompt',
            localId: 'prompt-local',
            seq: 1_601,
            createdAt: 1_601_000,
            invokedAt: null,
            status: 'queued'
        })
        const promptEcho = (): DecryptedMessage => ({ ...prompt(), invokedAt: 1_601_000, status: 'sent' })
        const getMessages = vi.fn()
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)
        ingestIncomingMessages(id, [prompt()])

        markMessagesConsumed(id, ['prompt-local'], 1_601_000, true)
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['target'])

        // The latest page includes the prompt but without the client-only marker.
        getMessages.mockResolvedValueOnce(latestResponse([target, promptEcho()], { epoch: 7 }))
        setMessageViewMode(id, 'tail')
        await syncTailMessages(api, id)
        expect(getMessageWindowState(id).messages.find((message) => message.localId === 'prompt-local')?.steered).toBe(true)

        // A later navigation fetches the prompt again from the server.
        api.getMessageContext = vi.fn(async () => contextResponse([target, promptEcho()], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))
        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

        const state = getMessageWindowState(id)
        const restored = state.messages.find((message) => message.localId === 'prompt-local')
        expect(restored?.invokedAt).toBe(1_601_000)
        expect(restored?.steered).toBe(true)
    })

    it('leaves rows a catch-up lists past a gap that opened meanwhile to forward paging', async () => {
        const id = sessionId('catch-up-gap-opened-in-flight')
        const { api, getMessages, server } = await openAndLoadOlder(id, 3)
        setMessageViewMode(id, 'history')
        const prompt = (invokedAt: number | null) => makeUserMessage({
            id: 'prompt', localId: 'prompt-local', seq: TOTAL + 3, createdAt: (TOTAL + 3) * 1_000,
            invokedAt, status: invokedAt === null ? 'queued' : 'sent'
        })
        ingestIncomingMessages(id, [prompt(null)])
        const catchUp = deferred<MessagesResponse>()
        getMessages.mockImplementationOnce(async () => await catchUp.promise)
        const syncing = syncTailMessages(api, id)
        await vi.waitFor(() => expect(getMessageWindowState(id).isSyncingTail).toBe(true))

        // Live rows overflow the full history window, so its newest rows go.
        ingestIncomingMessages(id, [row(TOTAL + 1), row(TOTAL + 2)])
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
        const shown = () => getMessageWindowState(id).messages.map((message) => message.id)
        const before = shown().filter((messageId) => messageId !== 'prompt')
        expect(before).not.toContain(row(TOTAL + 2).id)

        server.head = TOTAL + 4
        const at = (TOTAL + 4) * 1_000
        catchUp.resolve(afterResponse([row(TOTAL + 1), row(TOTAL + 2), prompt((TOTAL + 3) * 1_000), row(TOTAL + 4)], {
            epoch: 0,
            hasMore: false,
            nextAfterAt: at,
            nextAfterSeq: TOTAL + 4,
            snapshotHeadAt: at,
            snapshotHeadSeq: TOTAL + 4
        }))
        await syncing
        expect(shown()).toEqual(before)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)

        await fetchNewerMessages(api, id)
        expect(shown()).toContain(row(TOTAL + 4).id)
    })

    it('keeps a live row reachable when it overflows a caught-up history window', async () => {
        const id = sessionId('evicted-live-head-merge')
        const { api, server } = await openAndLoadOlder(id, 5)
        await fetchNewerMessages(api, id)
        expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
        // A caught-up history window sitting exactly on the 600-row budget.
        expect(getMessageWindowState(id).messages).toHaveLength(HISTORY_WINDOW_SIZE)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)

        // Its own merge evicts the row, before any caller records it as the head.
        server.head = TOTAL + 1
        ingestIncomingMessages(id, [row(TOTAL + 1)])
        expect(seqs(id)).not.toContain(TOTAL + 1)
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)

        expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
        expect(seqs(id)).toContain(TOTAL + 1)
    })
})

describe('search-target message context', () => {
    it('lets an initial tail sync register before requesting search context', async () => {
        const id = sessionId('search-context-initial-tail-race')
        const latest = makeAgentMessage({ id: 'latest', seq: 100, at: 100_000 })
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const tailResponse = deferred<MessagesResponse>()
        const getMessages = vi.fn(async () => await tailResponse.promise)
        const getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))
        const api = createApi(getMessages)
        api.getMessageContext = getMessageContext

        const loading = loadMessageContext(api, id, 'target')
        const syncing = syncTailMessages(api, id)
        await Promise.resolve()
        expect(getMessageContext).not.toHaveBeenCalled()

        tailResponse.resolve(latestResponse([latest], { epoch: 7 }))
        await syncing
        await expect(loading).resolves.toBe(true)
        expect(getMessageContext).toHaveBeenCalledWith(id, 'target')
    })

    it('waits for an active tail reconciliation before loading the searched context', async () => {
        const id = sessionId('search-context-tail-race')
        const latest = makeAgentMessage({ id: 'latest', seq: 100, at: 100_000 })
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const tailResponse = deferred<MessagesResponse>()
        const getMessages = vi.fn(async () => await tailResponse.promise)
        const getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))
        const api = createApi(getMessages)
        api.getMessageContext = getMessageContext

        const syncing = syncTailMessages(api, id)
        await vi.waitFor(() => expect(getMessageWindowState(id).isSyncingTail).toBe(true))
        const loading = loadMessageContext(api, id, 'target')
        await Promise.resolve()
        expect(getMessageContext).not.toHaveBeenCalled()

        tailResponse.resolve(latestResponse([latest], { epoch: 7 }))
        await syncing
        await expect(loading).resolves.toBe(true)
        expect(getMessageContext).toHaveBeenCalledWith(id, 'target')
    })

    it('loads a bounded context, enters history mode, and preserves the latest reset boundary', async () => {
        const id = sessionId('search-context')
        const latest = makeAgentMessage({ id: 'latest', seq: 100, at: 100_000 })
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const before = makeAgentMessage({ id: 'before', seq: 39, at: 39_000 })
        const after = makeAgentMessage({ id: 'after', seq: 41, at: 41_000 })
        const getMessages = vi.fn(async () => latestResponse([latest], { epoch: 7 }))
        const getMessageContext = vi.fn(async () => contextResponse([before, target, after], {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 39_000,
            nextBeforeSeq: 39,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))
        const api = createApi(getMessages)
        api.getMessageContext = getMessageContext

        await syncTailMessages(api, id)
        const historyVersion = getMessageWindowState(id).historyVersion

        await expect(loadMessageContext(api, id, 'target')).resolves.toBe(true)

        expect(getMessageContext).toHaveBeenCalledWith(id, 'target')
        expect(getMessageWindowState(id)).toMatchObject({
            messages: [before, target, after],
            hasMore: true,
            viewMode: 'history',
            isLoadingMore: false,
            historyVersion: historyVersion + 1
        })

        setMessageViewMode(id, 'tail')
        expect(getMessageWindowState(id)).toMatchObject({
            viewMode: 'tail',
            epoch: null
        })
    })

    it('preserves acknowledgement and SSE updates received during a context request', async () => {
        const id = sessionId('search-context-concurrent-updates')
        const queued = makeUserMessage({
            id: 'queued',
            seq: 1,
            localId: 'queued-local',
            createdAt: 1_000,
            invokedAt: null,
            status: 'queued'
        })
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const concurrent = makeAgentMessage({ id: 'concurrent', seq: 41, at: 41_000 })
        ingestIncomingMessages(id, [queued])

        const response = deferred<MessageContextResponse>()
        const getMessageContext = vi.fn(async () => await response.promise)
        const api = createApi(vi.fn(async () => latestResponse([])))
        api.getMessageContext = getMessageContext

        const loading = loadMessageContext(api, id, target.id)
        await vi.waitFor(() => expect(getMessageContext).toHaveBeenCalledWith(id, target.id))

        markMessagesConsumed(id, ['queued-local'], 5_000)
        ingestIncomingMessages(id, [concurrent])

        response.resolve(contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            // The head this response reports is the target row itself; a
            // live row 41 arrives separately over SSE.
            snapshotHeadAt: 40_000,
            snapshotHeadSeq: 40,
            targetMessageId: target.id
        }))

        await expect(loading).resolves.toBe(true)

        expect(getMessageWindowState(id).messages).toEqual(expect.arrayContaining([
            expect.objectContaining({ id: queued.id, status: 'sent', invokedAt: 5_000 }),
            expect.objectContaining({ id: concurrent.id }),
            expect.objectContaining({ id: target.id })
        ]))
    })

    describe('live rows while a context far from the head loads', () => {
        /** An ordinary latest window holding rows 30..40, with no forward gap. */
        async function openLatestWindow(id: string) {
            const getMessages = vi.fn(async (_id: string, _query: {
                beforeSeq?: number | null
                afterSeq?: number | null
                limit?: number
            }) => latestResponse([], { epoch: 7 }))
            const rows = Array.from({ length: 11 }, (_, index) => makeAgentMessage({
                id: `row-${30 + index}`,
                seq: 30 + index,
                at: (30 + index) * 1_000
            }))
            getMessages.mockResolvedValueOnce(latestResponse(rows, { epoch: 7 }))
            const api = createApi(getMessages)
            await syncTailMessages(api, id)
            expect(getMessageWindowState(id).hasMoreNewer).toBe(false)
            return { api, getMessages }
        }

        it('leaves a live row to forward paging instead of gluing it behind old history', async () => {
            const id = sessionId('context-live-row-past-cursor')
            const { api, getMessages } = await openLatestWindow(id)
            const target = makeAgentMessage({ id: 'row-10', seq: 10, at: 10_000 })
            const stale = deferred<MessageContextResponse>()
            api.getMessageContext = vi.fn(async () => await stale.promise)

            const loading = loadMessageContext(api, id, 'row-10')
            await vi.waitFor(() => expect(api.getMessageContext).toHaveBeenCalledWith(id, 'row-10'))

            // A live row lands while the context request is in flight.
            const live = makeAgentMessage({ id: 'row-41', seq: 41, at: 41_000 })
            ingestIncomingMessages(id, [live])

            // The context stops short of the head it reports, so the live
            // row belongs after everything in it: forward paging delivers it.
            stale.resolve(contextResponse([target], {
                epoch: 7,
                hasMore: false,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10,
                snapshotHeadAt: 40_000,
                snapshotHeadSeq: 40,
                targetMessageId: 'row-10'
            }))
            expect(await loading).toBe(true)
            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).toEqual(['row-10'])
            expect(state.hasMoreNewer).toBe(true)

            const page = Array.from({ length: 31 }, (_, index) => makeAgentMessage({
                id: `row-${11 + index}`,
                seq: 11 + index,
                at: (11 + index) * 1_000
            }))
            getMessages.mockResolvedValueOnce(afterResponse(page, {
                epoch: 7,
                hasMore: false,
                nextAfterAt: 41_000,
                nextAfterSeq: 41,
                snapshotHeadAt: 41_000,
                snapshotHeadSeq: 41
            }))
            expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
            const caught = getMessageWindowState(id)
            expect(caught.messages.map((message) => message.id)).toContain('row-41')
            expect(caught.messages.at(-1)?.id).toBe('row-41')
            expect(caught.hasMoreNewer).toBe(false)
        })

        it.each([
            ['with its server id', 'prompt', 41],
            ['still optimistic', 'prompt-local', null]
        ])('leaves a prompt consumed during the request to forward paging (%s)', async (_label, heldId, heldSeq) => {
            const id = sessionId(`context-consumed-${heldId}-past-cursor`)
            const { api, getMessages } = await openLatestWindow(id)
            const queued = makeUserMessage({
                id: 'prompt',
                localId: 'prompt-local',
                seq: 41,
                createdAt: 41_000,
                invokedAt: null,
                status: 'queued'
            })
            ingestIncomingMessages(id, [{ ...queued, id: heldId, seq: heldSeq }])
            const target = makeAgentMessage({ id: 'row-10', seq: 10, at: 10_000 })
            const stale = deferred<MessageContextResponse>()
            api.getMessageContext = vi.fn(async () => await stale.promise)

            const loading = loadMessageContext(api, id, 'row-10')
            await vi.waitFor(() => expect(api.getMessageContext).toHaveBeenCalledWith(id, 'row-10'))

            // The prompt is consumed while the request runs; without a
            // forward gap it stays in the window as an invoked row.
            markMessagesConsumed(id, ['prompt-local'], 41_000)
            expect(getMessageWindowState(id).messages.some((message) => message.id === heldId)).toBe(true)

            // The hub answered before the consumption, so it lists the prompt.
            stale.resolve(contextResponse([target, queued], {
                epoch: 7,
                hasMore: false,
                nextBeforeAt: 10_000,
                nextBeforeSeq: 10,
                snapshotHeadAt: 40_000,
                snapshotHeadSeq: 40,
                targetMessageId: 'row-10'
            }))
            expect(await loading).toBe(true)
            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).toEqual(['row-10'])
            expect(state.hasMoreNewer).toBe(true)

            getMessages.mockResolvedValueOnce(afterResponse([{ ...makeUserMessage({
                id: 'prompt',
                localId: 'prompt-local',
                seq: 41,
                createdAt: 41_000,
                invokedAt: 41_000,
                status: 'sent'
            }) }], {
                epoch: 7,
                hasMore: false,
                nextAfterAt: 41_000,
                nextAfterSeq: 41,
                snapshotHeadAt: 41_000,
                snapshotHeadSeq: 41
            }))
            expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
            const caught = getMessageWindowState(id)
            expect(caught.messages.at(-1)?.id).toBe('prompt')
            expect(caught.messages.at(-1)?.invokedAt).toBe(41_000)
        })

        it('keeps a live row when the context reaches the head of its own response', async () => {
            const id = sessionId('context-live-row-at-head')
            const { api } = await openLatestWindow(id)
            const target = makeAgentMessage({ id: 'row-40', seq: 40, at: 40_000 })
            const stale = deferred<MessageContextResponse>()
            api.getMessageContext = vi.fn(async () => await stale.promise)

            const loading = loadMessageContext(api, id, 'row-40')
            await vi.waitFor(() => expect(api.getMessageContext).toHaveBeenCalledWith(id, 'row-40'))

            const live = makeAgentMessage({ id: 'row-41', seq: 41, at: 41_000 })
            ingestIncomingMessages(id, [live])

            // Nothing followed the target when the hub answered, so the live
            // row continues the context without a gap.
            stale.resolve(contextResponse([target], {
                epoch: 7,
                hasMore: false,
                nextBeforeAt: 40_000,
                nextBeforeSeq: 40,
                snapshotHeadAt: 40_000,
                snapshotHeadSeq: 40,
                targetMessageId: 'row-40'
            }))
            expect(await loading).toBe(true)
            const state = getMessageWindowState(id)
            expect(state.messages.map((message) => message.id)).toEqual(['row-40', 'row-41'])
        })
    })

    it('accepts a resolved context target when the request uses a tool-call alias', async () => {
        const id = sessionId('search-context-tool-alias')
        const target = makeAgentMessage({ id: 'raw-target', seq: 40, at: 40_000 })
        const getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 40_000,
            snapshotHeadSeq: 40,
            targetMessageId: target.id
        }))
        const api = createApi(vi.fn(async () => latestResponse([])))
        api.getMessageContext = getMessageContext

        await expect(loadMessageContext(api, id, 'tool-call:call-1')).resolves.toBe(true)
        expect(getMessageContext).toHaveBeenCalledWith(id, 'tool-call:call-1')
        expect(getMessageWindowState(id).messages).toContainEqual(expect.objectContaining({ id: target.id }))
    })

    it('does not persist a stale latest-reset boundary for historical contexts', async () => {
        const id = sessionId('search-context-persistence')
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 39_000,
            nextBeforeSeq: 39,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: target.id
        }))
        const api = createApi(vi.fn(async () => latestResponse([])))
        api.getMessageContext = getMessageContext

        await expect(loadMessageContext(api, id, target.id)).resolves.toBe(true)
        await new Promise((resolve) => setTimeout(resolve, 250))

        const raw = sessionStorage.getItem(`hapi:message-window:v2:${id}`)
        expect(raw).toBeNull()

        const reloadedId = sessionId('search-context-persistence-reloaded')
        expect(getMessageWindowState(reloadedId).messages).toEqual([])
        expect(getMessageWindowState(reloadedId).requiresLatestReset).toBe(false)
    })

    it('forces a latest reset for legacy cached windows without the persisted flag', () => {
        const id = sessionId('legacy-history-cache')
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [makeAgentMessage({ id: 'legacy', seq: 40, at: 40_000 })],
            hasMore: true,
            oldestPositionAt: 40_000,
            oldestPositionSeq: 40,
        }))

        expect(getMessageWindowState(id).requiresLatestReset).toBe(true)
    })

    it('does not replace the current window when the target disappeared', async () => {
        const id = sessionId('search-context-missing')
        const latest = makeAgentMessage({ id: 'latest', seq: 1, at: 1_000 })
        const getMessages = vi.fn(async () => latestResponse([latest], { epoch: 1 }))
        const getMessageContext = vi.fn(async () => contextResponse([latest], {
            epoch: 1,
            hasMore: false,
            nextBeforeAt: 1_000,
            nextBeforeSeq: 1,
            snapshotHeadAt: 1_000,
            snapshotHeadSeq: 1,
            targetMessageId: 'missing'
        }))
        const api = createApi(getMessages)
        api.getMessageContext = getMessageContext

        await syncTailMessages(api, id)
        await expect(loadMessageContext(api, id, 'missing')).resolves.toBe(false)

        expect(getMessageWindowState(id)).toMatchObject({
            messages: [latest],
            isLoadingMore: false,
            viewMode: 'tail'
        })
    })

    it('drops a context load whose isCurrent turns false while it waits for a tail sync', async () => {
        const id = sessionId('search-context-replaced-during-tail-wait')
        const latest = makeAgentMessage({ id: 'latest', seq: 100, at: 100_000 })
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const tailResponse = deferred<MessagesResponse>()
        const getMessages = vi.fn(async () => await tailResponse.promise)
        const getMessageContext = vi.fn(async () => contextResponse([target], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 40_000,
            nextBeforeSeq: 40,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))
        const api = createApi(getMessages, getMessageContext)

        const syncing = syncTailMessages(api, id)
        await vi.waitFor(() => expect(getMessageWindowState(id).isSyncingTail).toBe(true))
        let current = true
        const loading = loadMessageContext(api, id, 'target', { isCurrent: () => current })
        await new Promise((resolve) => setTimeout(resolve, 0))
        current = false
        tailResponse.resolve(latestResponse([latest], { epoch: 7 }))
        await syncing
        const afterSync = getMessageWindowState(id)

        await expect(loading).resolves.toBe(false)
        expect(getMessageContext).not.toHaveBeenCalled()
        expect(getMessageWindowState(id).messages).toEqual(afterSync.messages)
        expect(getMessageWindowState(id).isLoadingMore).toBe(false)
        expect(getMessageWindowState(id).warning).toBeNull()
    })

    it('keeps the window when its context load is replaced while the request is pending', async () => {
        const id = sessionId('search-context-replaced-during-request')
        const latest = makeAgentMessage({ id: 'latest', seq: 100, at: 100_000 })
        const before = makeAgentMessage({ id: 'before', seq: 39, at: 39_000 })
        const target = makeAgentMessage({ id: 'target', seq: 40, at: 40_000 })
        const pending = deferred<MessageContextResponse>()
        const getMessageContext = vi.fn(async () => await pending.promise)
        const api = createApi(vi.fn(async () => latestResponse([latest], { epoch: 7 })), getMessageContext)
        await syncTailMessages(api, id)
        const beforeState = getMessageWindowState(id)
        expect(beforeState.requiresLatestReset).toBe(false)

        let current = true
        const loading = loadMessageContext(api, id, 'target', { isCurrent: () => current })
        await vi.waitFor(() => expect(getMessageContext).toHaveBeenCalledWith(id, 'target'))
        current = false
        pending.resolve(contextResponse([before, target], {
            epoch: 7,
            hasMore: true,
            nextBeforeAt: 39_000,
            nextBeforeSeq: 39,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'target'
        }))

        await expect(loading).resolves.toBe(false)
        expect(getMessageWindowState(id).messages).toEqual(beforeState.messages)
        expect(getMessageWindowState(id).requiresLatestReset).toBe(false)
        expect(getMessageWindowState(id).isLoadingMore).toBe(false)
        expect(getMessageWindowState(id).warning).toBeNull()
    })

    it('keeps the reset boundary when a missing-target response belongs to a replaced load', async () => {
        const id = sessionId('search-context-replaced-missing-target')
        const latest = makeAgentMessage({ id: 'latest', seq: 100, at: 100_000 })
        const pending = deferred<MessageContextResponse | null>()
        const getMessageContext = vi.fn(async () => await pending.promise)
        const api = createApi(vi.fn(async () => latestResponse([latest], { epoch: 7 })), getMessageContext)
        await syncTailMessages(api, id)
        const beforeState = getMessageWindowState(id)
        expect(beforeState.requiresLatestReset).toBe(false)

        let current = true
        const loading = loadMessageContext(api, id, 'missing', { isCurrent: () => current })
        await vi.waitFor(() => expect(getMessageContext).toHaveBeenCalledWith(id, 'missing'))
        current = false
        pending.resolve(contextResponse([latest], {
            epoch: 7,
            hasMore: false,
            nextBeforeAt: 100_000,
            nextBeforeSeq: 100,
            snapshotHeadAt: 100_000,
            snapshotHeadSeq: 100,
            targetMessageId: 'missing'
        }))

        await expect(loading).resolves.toBe(false)
        expect(getMessageWindowState(id).messages).toEqual(beforeState.messages)
        expect(getMessageWindowState(id).requiresLatestReset).toBe(false)
        expect(getMessageWindowState(id).isLoadingMore).toBe(false)
        expect(getMessageWindowState(id).warning).toBeNull()
    })

    it('keeps the reset boundary and warning clear for a replaced null response', async () => {
        const id = sessionId('search-context-replaced-null-response')
        const latest = makeAgentMessage({ id: 'latest', seq: 100, at: 100_000 })
        const pending = deferred<MessageContextResponse | null>()
        const getMessageContext = vi.fn(async () => await pending.promise)
        const api = createApi(vi.fn(async () => latestResponse([latest], { epoch: 7 })), getMessageContext)
        await syncTailMessages(api, id)
        const beforeState = getMessageWindowState(id)
        expect(beforeState.requiresLatestReset).toBe(false)

        let current = true
        const loading = loadMessageContext(api, id, 'missing', { isCurrent: () => current })
        await vi.waitFor(() => expect(getMessageContext).toHaveBeenCalledWith(id, 'missing'))
        current = false
        pending.resolve(null)

        await expect(loading).resolves.toBe(false)
        expect(getMessageWindowState(id).messages).toEqual(beforeState.messages)
        expect(getMessageWindowState(id).requiresLatestReset).toBe(false)
        expect(getMessageWindowState(id).isLoadingMore).toBe(false)
        expect(getMessageWindowState(id).warning).toBeNull()
    })

    it('keeps the warning clear when a replaced context request fails', async () => {
        const id = sessionId('search-context-replaced-error')
        const latest = makeAgentMessage({ id: 'latest', seq: 100, at: 100_000 })
        const pending = deferred<MessageContextResponse | null>()
        const getMessageContext = vi.fn(async () => await pending.promise)
        const api = createApi(vi.fn(async () => latestResponse([latest], { epoch: 7 })), getMessageContext)
        await syncTailMessages(api, id)
        const beforeState = getMessageWindowState(id)

        let current = true
        const loading = loadMessageContext(api, id, 'target', { isCurrent: () => current })
        await vi.waitFor(() => expect(getMessageContext).toHaveBeenCalledWith(id, 'target'))
        current = false
        pending.reject(new Error('offline'))

        await expect(loading).resolves.toBe(false)
        expect(getMessageWindowState(id).messages).toEqual(beforeState.messages)
        expect(getMessageWindowState(id).requiresLatestReset).toBe(false)
        expect(getMessageWindowState(id).isLoadingMore).toBe(false)
        expect(getMessageWindowState(id).warning).toBeNull()
    })
})

describe('optimistic and queued-message operations', () => {
    it('replaces an optimistic row by localId and updates status in the canonical collection', () => {
        const id = sessionId('optimistic-replace')
        appendOptimisticMessage(id, makeUserMessage({
            id: 'local-1',
            localId: 'local-1',
            invokedAt: null,
            status: 'sending'
        }))
        ingestIncomingMessages(id, [makeUserMessage({
            id: 'server-1',
            seq: 1,
            localId: 'local-1',
            invokedAt: null
        })])
        updateMessageStatus(id, 'local-1', 'sent')

        expect(getMessageWindowState(id).messages).toHaveLength(1)
        expect(getMessageWindowState(id).messages[0]).toMatchObject({
            id: 'server-1',
            status: 'sent'
        })
    })

    it('marks queued rows consumed and reorders them by invoked position', () => {
        const id = sessionId('consumed')
        ingestIncomingMessages(id, [
            makeUserMessage({
                id: 'queued',
                seq: 1,
                localId: 'local-1',
                createdAt: 1_000,
                invokedAt: null,
                status: 'queued'
            }),
            makeAgentMessage({ id: 'agent', seq: 2, at: 2_000 })
        ])

        const beforeConsumed = getMessageWindowState(id).tailRevision
        markMessagesConsumed(id, ['local-1'], 3_000)

        expect(getMessageWindowState(id).messages.at(-1)).toMatchObject({
            id: 'queued',
            status: 'sent',
            invokedAt: 3_000
        })
        expect(getMessageWindowState(id).tailRevision).toBe(beforeConsumed + 1)
    })

    it('reconciles queued candidates without a secondary pending collection', () => {
        const id = sessionId('queued-reconcile')
        ingestIncomingMessages(id, [
            makeUserMessage({ id: 'stale', seq: 1, localId: 'local-stale', invokedAt: null }),
            makeUserMessage({ id: 'queued', seq: 2, localId: 'local-queued', invokedAt: null }),
            makeUserMessage({
                id: 'local-optimistic',
                localId: 'local-optimistic',
                invokedAt: null,
                status: 'sending'
            })
        ])
        updateMessageStatus(id, 'local-optimistic', 'queued')

        expect(new Set(getQueuedReconcileCandidateLocalIds(id))).toEqual(new Set([
            'local-stale',
            'local-queued',
            'local-optimistic'
        ]))
        reconcileQueuedLocalIds(
            id,
            ['local-stale', 'local-queued', 'local-optimistic'],
            ['local-queued']
        )

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['queued'])
    })

    it('removes a queued or optimistic row by localId idempotently', () => {
        const id = sessionId('remove')
        appendOptimisticMessage(id, makeUserMessage({
            id: 'local-1',
            localId: 'local-1',
            invokedAt: null,
            status: 'queued'
        }))

        removeOptimisticMessage(id, 'local-1')
        removeOptimisticMessage(id, 'local-1')

        expect(getMessageWindowState(id).messages).toEqual([])
    })
})

describe('V2 persistence boundary', () => {
    it('ignores the V1 pending-buffer state entirely', () => {
        const id = sessionId('ignore-v1')
        sessionStorage.setItem(`hapi:message-window:v1:${id}`, JSON.stringify({
            messages: [makeAgentMessage({ id: 'legacy', seq: 1, at: 1 })],
            pending: []
        }))

        expect(getMessageWindowState(id).messages).toEqual([])
    })

    it('hydrates V2 sending rows as queued reconciliation candidates', () => {
        const id = sessionId('hydrate-sending')
        sessionStorage.setItem(`hapi:message-window:v2:${id}`, JSON.stringify({
            messages: [makeUserMessage({
                id: 'local-1',
                localId: 'local-1',
                invokedAt: null,
                status: 'sending'
            })],
            hasMore: false,
            oldestPositionAt: null,
            oldestPositionSeq: null,
            newestPositionAt: null,
            newestPositionSeq: null,
            epoch: null
        }))

        expect(getMessageWindowState(id).messages[0]?.status).toBe('queued')
        expect(getQueuedReconcileCandidateLocalIds(id)).toEqual(['local-1'])
    })
})


describe('reasoning snapshot compaction', () => {
    it('keeps only the newest snapshot of each stream', () => {
        const id = sessionId('reasoning-compaction')
        const snapshots = Array.from({ length: 5 }, (_, index) =>
            makeReasoningMessage(`snap-${index}`, 'stream-1', index + 1, index + 1)
        )
        const others = [
            makeUserMessage({ id: 'user-1', seq: 10, invokedAt: 10, createdAt: 10 }),
            makeUserMessage({ id: 'user-2', seq: 11, invokedAt: 11, createdAt: 11 })
        ]
        ingestIncomingMessages(id, [...snapshots, ...others])

        expect(getMessageWindowState(id).messages.map((message) => message.id))
            .toEqual(['snap-4', 'user-1', 'user-2'])
    })

    it('keeps the newest snapshot of every stream independently', () => {
        const id = sessionId('reasoning-multi-stream')
        ingestIncomingMessages(id, [
            makeReasoningMessage('a-1', 'stream-a', 1, 1),
            makeReasoningMessage('a-2', 'stream-a', 2, 2),
            makeReasoningMessage('b-1', 'stream-b', 3, 3),
            makeReasoningMessage('b-2', 'stream-b', 4, 4)
        ])

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['a-2', 'b-2'])
    })

    it('leaves messages without a reasoning stream untouched', () => {
        const id = sessionId('reasoning-unrelated')
        const messages = [
            makeUserMessage({ id: 'user-1', seq: 1, invokedAt: 1, createdAt: 1 }),
            makeAgentRunMessage('run-1', 2, 2),
            makeAgentRunMessage('run-2', 3, 3)
        ]
        ingestIncomingMessages(id, messages)

        expect(getMessageWindowState(id).messages).toHaveLength(3)
    })

    it('spends the window budget on conversation rather than duplicate snapshots', () => {
        const id = sessionId('reasoning-window-budget')
        // A session already carrying a flood of stored snapshots: without
        // compaction they consume the whole window and the conversation that
        // surrounds them falls out of it.
        const flood = Array.from({ length: VISIBLE_WINDOW_SIZE }, (_, index) =>
            makeReasoningMessage(`flood-${index}`, 'stream-1', index + 1, index + 1)
        )
        const conversation = Array.from({ length: 50 }, (_, index) =>
            makeUserMessage({
                id: `talk-${index}`,
                seq: VISIBLE_WINDOW_SIZE + index + 1,
                invokedAt: VISIBLE_WINDOW_SIZE + index + 1,
                createdAt: VISIBLE_WINDOW_SIZE + index + 1
            })
        )
        ingestIncomingMessages(id, [...flood, ...conversation])

        const kept = getMessageWindowState(id).messages
        for (const message of conversation) {
            expect(kept.some((candidate) => candidate.id === message.id)).toBe(true)
        }
        expect(kept.filter((message) => message.id.startsWith('flood-'))).toHaveLength(1)
    })

    // The seq bounds are a view over what the window currently holds; the
    // cursor that drives older-page requests is the server's own
    // `nextBefore*`, which compaction never touches. Pinning the bounds keeps
    // that distinction honest if the two are ever conflated.
    it('derives its seq bounds from the surviving rows', () => {
        const id = sessionId('reasoning-bounds')
        ingestIncomingMessages(id, [
            makeReasoningMessage('snap-1', 'stream-1', 1, 1),
            makeReasoningMessage('snap-2', 'stream-1', 2, 2),
            makeUserMessage({ id: 'user-1', seq: 3, invokedAt: 3, createdAt: 3 })
        ])

        const state = getMessageWindowState(id)
        expect(state.oldestSeq).toBe(2)
        expect(state.newestSeq).toBe(3)
    })
})

describe('gap recovery', () => {
    function toolCallRow(id: string, seq: number, at: number, status: 'in_progress' | 'completed'): DecryptedMessage {
        return {
            id,
            seq,
            localId: null,
            content: {
                role: 'agent',
                content: { type: 'codex', data: { type: 'tool-call', callId: 'call-1', name: 'Bash', input: { command: 'ls' }, status } }
            },
            createdAt: at,
            invokedAt: at
        } as DecryptedMessage
    }

    function mergedContentOf(state: ReturnType<typeof getMessageWindowState>): unknown {
        return state.messages.find(message => message.id === 'call-row')?.content
    }

    it('replaces a merged row with its current content after a gap resume', async () => {
        const id = sessionId('gap-recovery')
        const stale = toolCallRow('call-row', 10, 1_000, 'in_progress')
        const merged = toolCallRow('call-row', 10, 1_000, 'completed')
        let latestPayload = stale
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                // The cursor delta after the gap is empty: the merged row kept
                // its original position, which is why the window must be
                // invalidated instead of synced incrementally.
                return afterResponse([], {
                    epoch: 1,
                    nextAfterAt: 1_000,
                    nextAfterSeq: 10,
                    snapshotHeadAt: 1_000,
                    snapshotHeadSeq: 10
                })
            }
            return latestResponse([latestPayload], { epoch: 1 })
        })

        await syncTailMessages(api, id)
        expect(mergedContentOf(getMessageWindowState(id))).toEqual(stale.content)

        // While the window is disconnected the hub merges the tick in place;
        // the next latest page carries the merged content.
        latestPayload = merged
        await recoverWindowAfterGapResume(api, id)

        const state = getMessageWindowState(id)
        expect(mergedContentOf(state)).toEqual(merged.content)
        expect(state.messages).toHaveLength(1)
    })

    it('keeps the stale merged row when only a cursor sync runs (documents the gap hole)', async () => {
        const id = sessionId('gap-cursor-only')
        const stale = toolCallRow('call-row', 10, 1_000, 'in_progress')
        const merged = toolCallRow('call-row', 10, 1_000, 'completed')
        let latestPayload = stale
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                return afterResponse([], {
                    epoch: 1,
                    nextAfterAt: 1_000,
                    nextAfterSeq: 10,
                    snapshotHeadAt: 1_000,
                    snapshotHeadSeq: 10
                })
            }
            return latestResponse([latestPayload], { epoch: 1 })
        })

        await syncTailMessages(api, id)
        expect(mergedContentOf(getMessageWindowState(id))).toEqual(stale.content)

        // The hub merged the tick, but a bare cursor sync never re-delivers it.
        latestPayload = merged
        await syncTailMessages(api, id)

        expect(mergedContentOf(getMessageWindowState(id))).toEqual(stale.content)
    })

    it('preserves loaded older rows, hasMore and the oldest cursor across gap recovery', async () => {
        const id = sessionId('gap-recovery-history')
        const older = makeUserMessage({ id: 'older-1', seq: 5, invokedAt: 900, createdAt: 900 })
        const stale = toolCallRow('call-row', 10, 1_000, 'in_progress')
        const merged = toolCallRow('call-row', 10, 1_000, 'completed')
        let latestPayload: DecryptedMessage[] = [older, stale]
        let latestPage = { hasMore: true, nextBeforeAt: 900, nextBeforeSeq: 5 }
        const olderQueries: Array<{ beforeAt?: number | null; beforeSeq?: number | null }> = []
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                return afterResponse([], {
                    epoch: 1,
                    nextAfterAt: 1_000,
                    nextAfterSeq: 10,
                    snapshotHeadAt: 1_000,
                    snapshotHeadSeq: 10
                })
            }
            if (query.beforeAt !== undefined) {
                olderQueries.push(query)
                return beforeResponse([], { epoch: 1, hasMore: false, nextBeforeAt: null, nextBeforeSeq: null })
            }
            // The recovery latest page carries the merged tick and its own
            // older bound; rows older than the newest page are not re-fetched.
            return latestResponse(latestPayload, { epoch: 1, ...latestPage })
        })

        await syncTailMessages(api, id)
        const before = getMessageWindowState(id)
        expect(before.messages).toHaveLength(2)
        expect(before.hasMore).toBe(true)
        expect(before.oldestSeq).toBe(5)

        // While disconnected the hub merged the tick in place; the recovery
        // latest page only holds the newest rows.
        latestPayload = [merged]
        latestPage = { hasMore: true, nextBeforeAt: 1_000, nextBeforeSeq: 10 }
        await recoverWindowAfterGapResume(api, id)

        const state = getMessageWindowState(id)
        expect(state.messages.map((message) => message.id)).toEqual(['older-1', 'call-row'])
        expect(mergedContentOf(state)).toEqual(merged.content)
        expect(state.messages.find((message) => message.id === 'older-1')?.content).toEqual(older.content)
        expect(state.hasMore).toBe(true)
        expect(state.oldestSeq).toBe(5)

        // The preserved oldest cursor: the next older-page load pages from
        // the loaded history, not from the recovery page's own bound.
        const outcome = await fetchOlderMessages(api, id)
        expect(outcome.kind).toBe('applied')
        expect(olderQueries).toEqual([{ beforeAt: 900, beforeSeq: 5, limit: 200 }])
    })

    it('catches up the disconnected interval before the recovery latest page', async () => {
        const id = sessionId('gap-recovery-interval')
        const cached = [
            makeUserMessage({ id: 'r15', seq: 15, invokedAt: 1_500, createdAt: 1_500 }),
            makeUserMessage({ id: 'r20', seq: 20, invokedAt: 2_000, createdAt: 2_000 })
        ]
        // Rows that arrived while disconnected but fall between the cached
        // tail and the recovery latest page's oldest row.
        const interval = [21, 22, 23, 24, 25].map((seq) => (
            makeUserMessage({ id: `r${seq}`, seq, invokedAt: seq * 100, createdAt: seq * 100 })
        ))
        // The recovery latest page only holds the newest rows: upserting it
        // alone would leave rows 21-25 as a permanent hole below the advanced
        // newest cursor.
        const page = [26, 27, 28, 29, 30].map((seq) => (
            makeUserMessage({ id: `r${seq}`, seq, invokedAt: seq * 100, createdAt: seq * 100 })
        ))
        let latestPayload = cached
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                return afterResponse(interval, {
                    epoch: 1,
                    nextAfterAt: 3_000,
                    nextAfterSeq: 30,
                    snapshotHeadAt: 3_000,
                    snapshotHeadSeq: 30
                })
            }
            return latestResponse(latestPayload, { epoch: 1 })
        })

        await syncTailMessages(api, id)
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['r15', 'r20'])

        latestPayload = page
        await recoverWindowAfterGapResume(api, id)

        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'r15', 'r20', 'r21', 'r22', 'r23', 'r24', 'r25', 'r26', 'r27', 'r28', 'r29', 'r30'
        ])
    })

    it('replaces retained rows when gap recovery observes a different epoch', async () => {
        const id = sessionId('gap-recovery-epoch')
        const keep = makeUserMessage({ id: 'keep-1', seq: 5, invokedAt: 500, createdAt: 500 })
        const removed = makeUserMessage({ id: 'removed-1', seq: 6, invokedAt: 600, createdAt: 600 })
        const stale = toolCallRow('tool-1', 10, 1_000, 'in_progress')
        const stalePayload: DecryptedMessage[] = [keep, removed, stale]
        let latestPayload = stalePayload
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                return afterResponse([], {
                    epoch: 1,
                    nextAfterAt: 1_000,
                    nextAfterSeq: 10,
                    snapshotHeadAt: 1_000,
                    snapshotHeadSeq: 10
                })
            }
            // The catch-up cursor sync still sees the old epoch; the recovery
            // page comes back under the new one.
            return latestResponse(latestPayload, { epoch: latestPayload === stalePayload ? 1 : 2 })
        })

        await syncTailMessages(api, id)
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual([
            'keep-1', 'removed-1', 'tool-1'
        ])

        // A remote rewind removed the row while we were disconnected and the
        // messages-invalidated event was missed; the recovery page comes back
        // under a new epoch without the removed row.
        latestPayload = [keep, toolCallRow('tool-1', 10, 1_000, 'completed')]
        await recoverWindowAfterGapResume(api, id)

        const state = getMessageWindowState(id)
        expect(state.messages.map((message) => message.id)).toEqual(['keep-1', 'tool-1'])
        expect(state.messages.find((message) => message.id === 'tool-1')?.content)
            .toEqual(toolCallRow('tool-1', 10, 1_000, 'completed').content)
        expect(state.epoch).toBe(2)
    })

    it('does not advance to the latest page when the catch-up fails, and retries on the next recovery', async () => {
        const id = sessionId('gap-recovery-catchup-fail')
        const cached = makeUserMessage({ id: 'row-10', seq: 10, invokedAt: 1_000, createdAt: 1_000 })
        const caughtUp = [11, 12, 13, 14, 15].map((seq) => (
            makeUserMessage({ id: `row-${seq}`, seq, invokedAt: seq * 100, createdAt: seq * 100 })
        ))
        let latestPayload: DecryptedMessage[] = [cached]
        let catchUpCalls = 0
        let latestCalls = 0
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                catchUpCalls += 1
                if (catchUpCalls === 1) {
                    throw new Error('catch-up request failed')
                }
                return afterResponse(caughtUp, {
                    epoch: 1,
                    nextAfterAt: 1_500,
                    nextAfterSeq: 15,
                    snapshotHeadAt: 1_500,
                    snapshotHeadSeq: 15
                })
            }
            latestCalls += 1
            return latestResponse(latestPayload, { epoch: 1 })
        })

        await syncTailMessages(api, id)
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(['row-10'])
        expect(latestCalls).toBe(1)

        // The catch-up request fails; the latest page would succeed. Advancing
        // to it anyway would strand rows 11-15 below the advanced newest
        // cursor, so recovery must stop at the failed catch-up.
        latestPayload = caughtUp
        await recoverWindowAfterGapResume(api, id)

        const state = getMessageWindowState(id)
        expect(state.messages.map((message) => message.id)).toEqual(['row-10'])
        expect(state.newestSeq).toBe(10)
        expect(latestCalls).toBe(1)
        expect(state.warning).toBeTruthy()

        // The next recovery retries the catch-up with the original cursor and
        // only then reconciles the latest page.
        await recoverWindowAfterGapResume(api, id)

        const retried = getMessageWindowState(id)
        expect(retried.messages.map((message) => message.id)).toEqual([
            'row-10', 'row-11', 'row-12', 'row-13', 'row-14', 'row-15'
        ])
        expect(retried.newestSeq).toBe(15)
        expect(retried.warning).toBeNull()
    })

    it('keeps the loaded history window across a no-news recovery', async () => {
        const id = sessionId('gap-recovery-budget-2')
        const newestRows = Array.from({ length: 400 }, (_, i) => (
            makeUserMessage({ id: `r${301 + i}`, seq: 301 + i, invokedAt: (301 + i) * 10, createdAt: (301 + i) * 10 })
        ))
        const olderRows = Array.from({ length: 300 }, (_, i) => (
            makeUserMessage({ id: `r${1 + i}`, seq: 1 + i, invokedAt: (1 + i) * 10, createdAt: (1 + i) * 10 })
        ))
        const newestPage = newestRows.slice(-200)
        let latestCalls = 0
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                return afterResponse([], {
                    epoch: 1,
                    nextAfterAt: 6_000,
                    nextAfterSeq: 600,
                    snapshotHeadAt: 6_000,
                    snapshotHeadSeq: 600
                })
            }
            if (query.beforeAt !== undefined) {
                return beforeResponse(olderRows, { epoch: 1, hasMore: true, nextBeforeAt: 10, nextBeforeSeq: 1 })
            }
            latestCalls += 1
            // Initial sync: newest 400. Recovery's latest page: newest 200.
            return latestResponse(latestCalls === 1 ? newestRows : newestPage, {
                epoch: 1,
                hasMore: true,
                nextBeforeAt: latestCalls === 1 ? 3_010 : 4_010,
                nextBeforeSeq: latestCalls === 1 ? 301 : 401
            })
        })

        await syncTailMessages(api, id)
        await fetchOlderMessages(api, id)
        const loaded = getMessageWindowState(id)
        expect(loaded.messages).toHaveLength(700)
        expect(loaded.oldestSeq).toBe(1)

        // A same-epoch reconnect with no new messages must not shrink the
        // loaded history below what the reader already had: the upsert's trim
        // uses the window's own history budget, not the 400-row tail budget.
        await recoverWindowAfterGapResume(api, id)

        const state = getMessageWindowState(id)
        expect(state.messages).toHaveLength(700)
        expect(state.messages.some((message) => message.id === 'r1')).toBe(true)
        expect(state.oldestSeq).toBe(1)
        expect(state.hasMore).toBe(true)
    })

    it('refreshes a retained non-terminal tool-call row the latest page cannot reach', async () => {
        const id = sessionId('gap-recovery-row-refresh')
        const cachedTail = Array.from({ length: 9 }, (_, i) => (
            makeUserMessage({ id: `n${1 + i}`, seq: 1 + i, invokedAt: (1 + i) * 10, createdAt: (1 + i) * 10 })
        ))
        const stale = toolCallRow('call-row', 10, 1_000, 'in_progress')
        const missed = Array.from({ length: 300 }, (_, i) => (
            makeUserMessage({ id: `n${11 + i}`, seq: 11 + i, invokedAt: (11 + i) * 10, createdAt: (11 + i) * 10 })
        ))
        const latestPage = missed.filter((message) => (message.seq ?? 0) >= 111)
        let catchUpCalls = 0
        let latestCalls = 0
        const contextQueries: string[] = []
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                catchUpCalls += 1
                if (catchUpCalls === 1) {
                    return afterResponse(missed.filter((message) => (message.seq ?? 0) <= 210), {
                        epoch: 1,
                        hasMore: true,
                        nextAfterAt: 2_100,
                        nextAfterSeq: 210,
                        snapshotHeadAt: 3_100,
                        snapshotHeadSeq: 310
                    })
                }
                return afterResponse(missed.filter((message) => (message.seq ?? 0) >= 211), {
                    epoch: 1,
                    hasMore: false,
                    nextAfterAt: 3_100,
                    nextAfterSeq: 310,
                    snapshotHeadAt: 3_100,
                    snapshotHeadSeq: 310
                })
            }
            latestCalls += 1
            if (latestCalls === 1) {
                return latestResponse([...cachedTail, stale], { epoch: 1, hasMore: true, nextBeforeAt: 10, nextBeforeSeq: 1 })
            }
            return latestResponse(latestPage, { epoch: 1, hasMore: true, nextBeforeAt: 1_110, nextBeforeSeq: 111 })
        }, async (_sessionId, messageId) => {
            contextQueries.push(messageId)
            return contextResponse([toolCallRow('call-row', 10, 1_000, 'completed')], {
                epoch: 1,
                nextBeforeAt: 10,
                nextBeforeSeq: 1,
                snapshotHeadAt: 3_100,
                snapshotHeadSeq: 310,
                targetMessageId: 'call-row'
            })
        })

        await syncTailMessages(api, id)
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(
            [...cachedTail.map((message) => message.id), 'call-row']
        )

        // The call was enriched while disconnected and 300 newer rows pushed it
        // beyond the latest page: the catch-up returns only newer rows and the
        // page starts at row 111, so only a by-id context refresh can converge
        // the cached card.
        await recoverWindowAfterGapResume(api, id)

        const state = getMessageWindowState(id)
        expect(contextQueries).toEqual(['call-row'])
        expect(mergedContentOf(state)).toEqual(toolCallRow('call-row', 10, 1_000, 'completed').content)
        expect(state.messages).toHaveLength(310)
        expect([...state.messages].sort((left, right) => (left.seq ?? 0) - (right.seq ?? 0)).map((message) => message.id)).toEqual(
            [...cachedTail.map((message) => message.id), 'call-row', ...missed.map((message) => message.id)]
        )
        expect(state.newestSeq).toBe(310)
    })

    it('skips the refresh sweep when no non-terminal rows sit outside the latest page', async () => {
        const id = sessionId('gap-recovery-sweep-skip')
        const cachedTail = Array.from({ length: 9 }, (_, i) => (
            makeUserMessage({ id: `n${1 + i}`, seq: 1 + i, invokedAt: (1 + i) * 10, createdAt: (1 + i) * 10 })
        ))
        const done = toolCallRow('call-row', 10, 1_000, 'completed')
        const missed = Array.from({ length: 300 }, (_, i) => (
            makeUserMessage({ id: `n${11 + i}`, seq: 11 + i, invokedAt: (11 + i) * 10, createdAt: (11 + i) * 10 })
        ))
        const latestPage = missed.filter((message) => (message.seq ?? 0) >= 111)
        const contextQueries: string[] = []
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                return afterResponse(missed, {
                    epoch: 1,
                    hasMore: false,
                    nextAfterAt: 3_100,
                    nextAfterSeq: 310,
                    snapshotHeadAt: 3_100,
                    snapshotHeadSeq: 310
                })
            }
            return latestResponse([...cachedTail, done], { epoch: 1, hasMore: true, nextBeforeAt: 10, nextBeforeSeq: 1 })
        }, async (_sessionId, messageId) => {
            contextQueries.push(messageId)
            return contextResponse([done], {
                epoch: 1,
                nextBeforeAt: 10,
                nextBeforeSeq: 1,
                snapshotHeadAt: 3_100,
                snapshotHeadSeq: 310,
                targetMessageId: 'call-row'
            })
        })

        await syncTailMessages(api, id)
        await recoverWindowAfterGapResume(api, id)

        // The only out-of-page tool-call row is terminal (merge status only
        // advances), so the sweep must issue zero extra requests.
        const state = getMessageWindowState(id)
        expect(contextQueries).toEqual([])
        expect(state.messages).toHaveLength(310)
        expect(mergedContentOf(state)).toEqual(done.content)
    })

    it('leaves the row as is and surfaces the usual warning when its context refresh fails', async () => {
        const id = sessionId('gap-recovery-refresh-fail')
        const cachedTail = Array.from({ length: 9 }, (_, i) => (
            makeUserMessage({ id: `n${1 + i}`, seq: 1 + i, invokedAt: (1 + i) * 10, createdAt: (1 + i) * 10 })
        ))
        const stale = toolCallRow('call-row', 10, 1_000, 'in_progress')
        const missed = Array.from({ length: 300 }, (_, i) => (
            makeUserMessage({ id: `n${11 + i}`, seq: 11 + i, invokedAt: (11 + i) * 10, createdAt: (11 + i) * 10 })
        ))
        const latestPage = missed.filter((message) => (message.seq ?? 0) >= 111)
        let latestCalls = 0
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                return afterResponse(missed, {
                    epoch: 1,
                    hasMore: false,
                    nextAfterAt: 3_100,
                    nextAfterSeq: 310,
                    snapshotHeadAt: 3_100,
                    snapshotHeadSeq: 310
                })
            }
            latestCalls += 1
            if (latestCalls === 1) {
                return latestResponse([...cachedTail, stale], { epoch: 1, hasMore: true, nextBeforeAt: 10, nextBeforeSeq: 1 })
            }
            return latestResponse(latestPage, { epoch: 1, hasMore: true, nextBeforeAt: 1_110, nextBeforeSeq: 111 })
        }, async () => {
            throw new Error('context fetch failed')
        })

        await syncTailMessages(api, id)
        await recoverWindowAfterGapResume(api, id)

        const state = getMessageWindowState(id)
        expect(mergedContentOf(state)).toEqual(stale.content)
        expect(state.warning).toBeTruthy()
        expect(state.messages).toHaveLength(310)
    })

    it('finishes the run with a warning when the context refresh finds no row', async () => {
        const id = sessionId('gap-recovery-refresh-missing')
        const cachedTail = Array.from({ length: 9 }, (_, i) => (
            makeUserMessage({ id: `n${1 + i}`, seq: 1 + i, invokedAt: (1 + i) * 10, createdAt: (1 + i) * 10 })
        ))
        const stale = toolCallRow('call-row', 10, 1_000, 'in_progress')
        const missed = Array.from({ length: 300 }, (_, i) => (
            makeUserMessage({ id: `n${11 + i}`, seq: 11 + i, invokedAt: (11 + i) * 10, createdAt: (11 + i) * 10 })
        ))
        const latestPage = missed.filter((message) => (message.seq ?? 0) >= 111)
        let latestCalls = 0
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                return afterResponse(missed, {
                    epoch: 1,
                    hasMore: false,
                    nextAfterAt: 3_100,
                    nextAfterSeq: 310,
                    snapshotHeadAt: 3_100,
                    snapshotHeadSeq: 310
                })
            }
            latestCalls += 1
            if (latestCalls === 1) {
                return latestResponse([...cachedTail, stale], { epoch: 1, hasMore: true, nextBeforeAt: 10, nextBeforeSeq: 1 })
            }
            return latestResponse(latestPage, { epoch: 1, hasMore: true, nextBeforeAt: 1_110, nextBeforeSeq: 111 })
        }, async () => null)

        await syncTailMessages(api, id)
        await recoverWindowAfterGapResume(api, id)

        // The context endpoint no longer knows the row: the sweep leaves it
        // as is, surfaces the warning, and — critically — finishes the run's
        // bookkeeping instead of leaving the window marked syncing.
        const state = getMessageWindowState(id)
        expect(mergedContentOf(state)).toEqual(stale.content)
        expect(state.warning).toBeTruthy()
        expect(state.isSyncingTail).toBe(false)
        expect(state.messages).toHaveLength(310)
    })

    it('marks the window for authoritative recovery when the context refresh answers under a different epoch', async () => {
        const id = sessionId('gap-recovery-refresh-epoch')
        const cachedTail = Array.from({ length: 9 }, (_, i) => (
            makeUserMessage({ id: `n${1 + i}`, seq: 1 + i, invokedAt: (1 + i) * 10, createdAt: (1 + i) * 10 })
        ))
        const stale = toolCallRow('call-row', 10, 1_000, 'in_progress')
        const missed = Array.from({ length: 300 }, (_, i) => (
            makeUserMessage({ id: `n${11 + i}`, seq: 11 + i, invokedAt: (11 + i) * 10, createdAt: (11 + i) * 10 })
        ))
        const latestPage = missed.filter((message) => (message.seq ?? 0) >= 111)
        let latestCalls = 0
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                return afterResponse(missed, {
                    epoch: 1,
                    hasMore: false,
                    nextAfterAt: 3_100,
                    nextAfterSeq: 310,
                    snapshotHeadAt: 3_100,
                    snapshotHeadSeq: 310
                })
            }
            latestCalls += 1
            if (latestCalls === 1) {
                return latestResponse([...cachedTail, stale], { epoch: 1, hasMore: true, nextBeforeAt: 10, nextBeforeSeq: 1 })
            }
            return latestResponse(latestPage, { epoch: 1, hasMore: true, nextBeforeAt: 1_110, nextBeforeSeq: 111 })
        }, async (_sessionId, messageId) => (
            contextResponse([toolCallRow(messageId, 10, 1_000, 'completed')], {
                epoch: 2,
                nextBeforeAt: 10,
                nextBeforeSeq: 1,
                snapshotHeadAt: 3_100,
                snapshotHeadSeq: 310,
                targetMessageId: messageId
            })
        ))

        await syncTailMessages(api, id)
        await recoverWindowAfterGapResume(api, id)

        // A refresh under a different epoch means server rows may have been
        // deleted since the page was fetched: the window is marked for the
        // authoritative replacement instead of being left marked syncing.
        const state = getMessageWindowState(id)
        expect(mergedContentOf(state)).toEqual(stale.content)
        expect(state.warning).toBeTruthy()
        expect(state.requiresLatestReset).toBe(true)
        expect(state.isSyncingTail).toBe(false)
    })

    it('leaves the window reset-marked when the recovery catch-up overflows the history budget', async () => {
        const id = sessionId('gap-recovery-overflow')
        const cached = Array.from({ length: 600 }, (_, i) => (
            makeUserMessage({ id: `r${1 + i}`, seq: 1 + i, invokedAt: (1 + i) * 10, createdAt: (1 + i) * 10 })
        ))
        const caughtUp = Array.from({ length: 200 }, (_, i) => (
            makeUserMessage({ id: `r${601 + i}`, seq: 601 + i, invokedAt: (601 + i) * 10, createdAt: (601 + i) * 10 })
        ))
        const recoveryPage = Array.from({ length: 200 }, (_, i) => (
            makeUserMessage({ id: `r${901 + i}`, seq: 901 + i, invokedAt: (901 + i) * 10, createdAt: (901 + i) * 10 })
        ))
        let latestCalls = 0
        let beforeCalls = 0
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                // The catch-up page overflows the 600-row history budget:
                // merging 601-800 into the held 1-600 trims the newer rows
                // away and marks the window for a reset.
                return afterResponse(caughtUp, {
                    epoch: 1,
                    hasMore: true,
                    nextAfterAt: 8_000,
                    nextAfterSeq: 800,
                    snapshotHeadAt: 11_000,
                    snapshotHeadSeq: 1_100
                })
            }
            if (query.beforeAt !== undefined) {
                beforeCalls += 1
                const from = beforeCalls === 1 ? 201 : 1
                return beforeResponse(cached.filter((message) => (message.seq ?? 0) >= from && (message.seq ?? 0) <= from + 199), {
                    epoch: 1,
                    hasMore: beforeCalls === 1,
                    nextBeforeAt: (from - 1) * 10,
                    nextBeforeSeq: from - 1
                })
            }
            latestCalls += 1
            if (latestCalls === 1) {
                return latestResponse(cached.filter((message) => (message.seq ?? 0) >= 401), {
                    epoch: 1,
                    hasMore: true,
                    nextBeforeAt: 4_000,
                    nextBeforeSeq: 400
                })
            }
            return latestResponse(recoveryPage, { epoch: 1, hasMore: true, nextBeforeAt: 9_010, nextBeforeSeq: 900 })
        })

        await syncTailMessages(api, id)
        setMessageViewMode(id, 'history')
        await fetchOlderMessages(api, id)
        await fetchOlderMessages(api, id)
        expect(getMessageWindowState(id).messages.map((message) => message.id)).toEqual(
            cached.map((message) => message.id)
        )

        // The catch-up overflowed: history-mode trimming kept rows 1-600,
        // dropped the caught-up 601-800, and marked the window for a reset.
        // The recovery must NOT reconcile the latest page on top of that —
        // rows 601-900 would sit between the two cursors, unreachable from
        // either.
        await recoverWindowAfterGapResume(api, id)

        const overflowed = getMessageWindowState(id)
        expect(overflowed.messages.map((message) => message.id)).toEqual(cached.map((message) => message.id))
        expect(overflowed.requiresLatestReset).toBe(true)
        expect(overflowed.pendingGapRecovery).toBe(false)
        expect(overflowed.warning).toBeNull()

        // Back at the tail, the next sync takes the reset-marked authoritative
        // replacement and closes the hole: the window becomes the fresh latest
        // page and older paging resumes from its bound.
        setMessageViewMode(id, 'tail')
        await syncTailMessages(api, id)

        const replaced = getMessageWindowState(id)
        expect(replaced.messages.map((message) => message.id)).toEqual(recoveryPage.map((message) => message.id))
        expect(replaced.requiresLatestReset).toBe(false)
        expect(replaced.pendingGapRecovery).toBe(false)
        expect(replaced.oldestSeq).toBe(901)
        expect(replaced.warning).toBeNull()
    })

    it('retries the row refresh on the next ordinary sync when the context request fails', async () => {
        const id = sessionId('gap-recovery-refresh-retry')
        const cachedTail = Array.from({ length: 9 }, (_, i) => (
            makeUserMessage({ id: `n${1 + i}`, seq: 1 + i, invokedAt: (1 + i) * 10, createdAt: (1 + i) * 10 })
        ))
        const stale = toolCallRow('call-row', 10, 1_000, 'in_progress')
        const missed = Array.from({ length: 300 }, (_, i) => (
            makeUserMessage({ id: `n${11 + i}`, seq: 11 + i, invokedAt: (11 + i) * 10, createdAt: (11 + i) * 10 })
        ))
        const latestPage = missed.filter((message) => (message.seq ?? 0) >= 111)
        let latestCalls = 0
        let contextCalls = 0
        const api = createApi(async (_sessionId, query) => {
            if (query.afterAt !== undefined) {
                return afterResponse(missed, {
                    epoch: 1,
                    hasMore: false,
                    nextAfterAt: 3_100,
                    nextAfterSeq: 310,
                    snapshotHeadAt: 3_100,
                    snapshotHeadSeq: 310
                })
            }
            latestCalls += 1
            if (latestCalls === 1) {
                return latestResponse([...cachedTail, stale], { epoch: 1, hasMore: true, nextBeforeAt: 10, nextBeforeSeq: 1 })
            }
            return latestResponse(latestPage, { epoch: 1, hasMore: true, nextBeforeAt: 1_110, nextBeforeSeq: 111 })
        }, async (_sessionId, messageId) => {
            contextCalls += 1
            if (contextCalls === 1) throw new Error('context fetch failed')
            return contextResponse([toolCallRow(messageId, 10, 1_000, 'completed')], {
                epoch: 1,
                nextBeforeAt: 10,
                nextBeforeSeq: 1,
                snapshotHeadAt: 3_100,
                snapshotHeadSeq: 310,
                targetMessageId: messageId
            })
        })

        await syncTailMessages(api, id)
        await recoverWindowAfterGapResume(api, id)

        // The failed refresh surfaces the warning and leaves the recovery
        // pending, so the next ORDINARY sync retries the sweep instead of
        // leaving the enriched cached call stale with no retry path.
        const failed = getMessageWindowState(id)
        expect(failed.warning).toBeTruthy()
        expect(failed.pendingGapRecovery).toBe(true)
        expect(contextCalls).toBe(1)

        await syncTailMessages(api, id)

        const state = getMessageWindowState(id)
        expect(contextCalls).toBe(2)
        expect(mergedContentOf(state)).toEqual(toolCallRow('call-row', 10, 1_000, 'completed').content)
        expect(state.pendingGapRecovery).toBe(false)
        expect(state.warning).toBeNull()
        expect(state.messages).toHaveLength(310)
    })

    describe('while someone reads older messages', () => {
        function row(seq: number, at = seq * 10): DecryptedMessage {
            return makeUserMessage({ id: `r${seq}`, seq, createdAt: at, invokedAt: at })
        }

        function rows(from: number, to: number): DecryptedMessage[] {
            return Array.from({ length: to - from + 1 }, (_, index) => row(from + index))
        }

        function idsOf(messages: DecryptedMessage[]): string[] {
            return messages.map((message) => message.id)
        }

        function shownIds(id: string): string[] {
            return idsOf(getMessageWindowState(id).messages)
        }

        /** Pages like the hub, which sends the latest page for a cursor of any other epoch. */
        function createHub(messages: DecryptedMessage[]) {
            const hub = { messages, epoch: 1, rewriteEpoch: 1 }
            const at = (message: DecryptedMessage) => message.invokedAt ?? message.createdAt
            const compare = (message: DecryptedMessage, cursorAt: number, cursorSeq: number) => (
                at(message) - cursorAt || message.seq! - cursorSeq
            )
            const getMessages = vi.fn<ApiClient['getMessages']>(async (_sessionId, query) => {
                const sorted = [...hub.messages].sort((left, right) => compare(left, at(right), right.seq!))
                const epochs = { epoch: hub.epoch, rewriteEpoch: hub.rewriteEpoch }
                const limit = query.limit ?? 50
                const head = sorted.at(-1)!
                if (query.afterAt != null && (query.epoch == null || query.epoch === hub.epoch)) {
                    const newer = sorted.filter((message) => compare(message, query.afterAt!, query.afterSeq!) > 0)
                    const page = newer.slice(0, limit)
                    return afterResponse(page, {
                        ...epochs,
                        hasMore: newer.length > limit,
                        nextAfterAt: page.length > 0 ? at(page.at(-1)!) : query.afterAt,
                        nextAfterSeq: page.length > 0 ? page.at(-1)!.seq! : query.afterSeq!,
                        snapshotHeadAt: at(head),
                        snapshotHeadSeq: head.seq!
                    })
                }
                const reachable = query.beforeAt != null
                    ? sorted.filter((message) => compare(message, query.beforeAt!, query.beforeSeq!) < 0)
                    : sorted
                const page = reachable.slice(-limit)
                const bounds = {
                    ...epochs,
                    hasMore: reachable.length > limit,
                    nextBeforeAt: at(page[0]!),
                    nextBeforeSeq: page[0]!.seq!
                }
                return query.beforeAt != null
                    ? beforeResponse(page, bounds)
                    : latestResponse(page, { ...bounds, reset: query.afterAt != null })
            })
            const getMessageContext = vi.fn<ApiClient['getMessageContext']>(async (_sessionId, messageId) => (
                contextResponse(hub.messages.filter((message) => message.id === messageId), {
                    epoch: hub.epoch,
                    nextBeforeAt: 0,
                    nextBeforeSeq: 0,
                    snapshotHeadAt: 0,
                    snapshotHeadSeq: 0,
                    targetMessageId: messageId
                })
            ))
            return Object.assign(hub, { api: createApi(getMessages, getMessageContext), getMessages, getMessageContext })
        }

        async function readBack(api: ApiClient, id: string, pages: number): Promise<void> {
            await syncTailMessages(api, id)
            setMessageViewMode(id, 'history')
            for (let page = 0; page < pages; page += 1) {
                await fetchOlderMessages(api, id)
            }
        }

        async function reconnect(api: ApiClient, id: string): Promise<void> {
            await Promise.all([
                recoverWindowAfterGapResume(api, id),
                // The queued-state check starts with this one.
                syncTailMessages(api, id, { ensureAfterCurrent: true })
            ])
        }

        async function pageToEnd(api: ApiClient, id: string): Promise<void> {
            for (let page = 0; page < 10; page += 1) {
                if ((await fetchNewerMessages(api, id)).kind === 'caught-up') return
            }
            throw new Error('Paging forward did not reach the end')
        }

        async function returnToTail(api: ApiClient, id: string): Promise<void> {
            setMessageViewMode(id, 'tail')
            await syncTailMessages(api, id, { ensureAfterCurrent: true })
        }

        it('keeps a window that lost its newest rows until the reader returns to the tail', async () => {
            const id = sessionId('gap-reader-trimmed')
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, 5)
            const held = shownIds(id)
            expect(held).toEqual(idsOf(rows(381, 1_180)))

            hub.messages.push(...rows(1_401, 1_450))
            await reconnect(hub.api, id)

            expect(shownIds(id)).toEqual(held)
            expect(getMessageWindowState(id)).toMatchObject({ hasMore: true, isSyncingTail: false, warning: null })
            expect(await fetchOlderMessages(hub.api, id)).toMatchObject({ kind: 'applied' })
            expect(shownIds(id)[0]).toBe('r181')

            await returnToTail(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf(rows(1_251, 1_450)))
            expect(getMessageWindowState(id).requiresLatestReset).toBe(false)
        })

        it.each([
            { name: 'reconnect', sync: reconnect },
            { name: 'refresh', sync: syncTailMessages }
        ])('catches up from its cursor on a $name when rows were only stored late', async ({ name, sync }) => {
            const id = sessionId(`gap-reader-late-row-${name}`)
            const hub = createHub(rows(1, 600))
            hub.messages[399] = toolCallRow('r400', 400, 4_000, 'in_progress')
            await readBack(hub.api, id, 1)
            expect(shownIds(id)).toEqual(idsOf(rows(381, 600)))

            hub.messages.push(row(601, 5_955), ...rows(602, 700))
            hub.epoch = 2
            await sync(hub.api, id)
            const caughtUp = [...rows(381, 595), row(601), ...rows(596, 600), ...rows(602, 700)]
            expect(shownIds(id)).toEqual(idsOf(caughtUp))

            // More than the latest page brings.
            hub.messages.push(...rows(701, 950))
            await sync(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf([...caughtUp, ...rows(701, 950)]))
            expect(getMessageWindowState(id)).toMatchObject({ requiresLatestReset: false, warning: null })

            // Late rows can also be older than the latest page. The tail finds
            // them because it still asks with the epoch of the loaded rows.
            await returnToTail(hub.api, id)
            expect(hub.getMessages).toHaveBeenLastCalledWith(id, expect.objectContaining({ afterSeq: 950, epoch: 1 }))
            expect(shownIds(id)).toEqual(idsOf(rows(751, 950)))
        })

        it.each([
            {
                moment: 'during the repeated request',
                intercept: ({ getMessages }: ReturnType<typeof createHub>, returnNow: () => void) => {
                    const answer = getMessages.getMockImplementation()!
                    getMessages.mockImplementationOnce(answer).mockImplementationOnce((session, query) => {
                        returnNow()
                        return answer(session, query)
                    })
                }
            },
            {
                moment: 'while a tool call is refreshed',
                intercept: ({ getMessageContext }: ReturnType<typeof createHub>, returnNow: () => void) => {
                    const answer = getMessageContext.getMockImplementation()!
                    getMessageContext.mockImplementationOnce((session, messageId) => {
                        returnNow()
                        return answer(session, messageId)
                    })
                }
            }
        ])('still finds an older late row when the reader returns to the tail $moment', async ({ moment, intercept }) => {
            const id = sessionId(`gap-reader-returns-late-row-${moment}`)
            const hub = createHub(rows(1, 600))
            hub.messages[389] = toolCallRow('r390', 390, 3_900, 'in_progress')
            await readBack(hub.api, id, 1)

            hub.messages.push(row(601, 3_955))
            hub.epoch = 2
            intercept(hub, () => void returnToTail(hub.api, id))
            await reconnect(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf(rows(401, 600)))

            setMessageViewMode(id, 'history')
            await fetchOlderMessages(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf([...rows(202, 395), row(601), ...rows(396, 600)]))
        })

        it('leaves no gap when the reader only returns to the tail for a moment during a catch-up', async () => {
            const id = sessionId('gap-reader-short-return')
            const hub = createHub(rows(1, 600))
            await readBack(hub.api, id, 1)

            hub.messages.push(...rows(601, 900))
            hub.epoch = 2
            const answer = hub.getMessages.getMockImplementation()!
            hub.getMessages.mockImplementationOnce(answer).mockImplementationOnce((session, query) => {
                ingestIncomingMessages(id, [row(900)])
                void returnToTail(hub.api, id)
                return answer(session, query)
            }).mockImplementationOnce((session, query) => {
                setMessageViewMode(id, 'history')
                return answer(session, query)
            })
            await reconnect(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf(rows(402, 900)))
        })

        it('keeps the oldest rows of a full window when the latest page adds one that was stored late', async () => {
            const id = sessionId('gap-reader-oldest-rows')
            const hub = createHub(rows(1, OLDER_LOAD_WINDOW_SIZE))
            await readBack(hub.api, id, 4)
            expect(shownIds(id)).toEqual(idsOf(rows(1, 800)))
            expect(getMessageWindowState(id).requiresLatestReset).toBe(false)

            hub.messages.push(row(801, 7_955))
            hub.epoch = 2
            await reconnect(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf([...rows(1, 795), row(801), ...rows(796, 799)]))

            await returnToTail(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf([...rows(602, 795), row(801), ...rows(796, 800)]))
        })

        it.each([
            { name: 'someone who reads older messages', mode: 'history', epoch: 2 },
            { name: 'the tail', mode: 'tail', epoch: 1 }
        ] as const)('leaves no gap for $name when many rows arrive during the recovery', async ({ mode, epoch }) => {
            const id = sessionId(`gap-reader-busy-recovery-${mode}`)
            const hub = createHub(rows(1, 600))
            await syncTailMessages(hub.api, id)
            setMessageViewMode(id, mode)
            hub.getMessages.mockImplementationOnce(async (_sessionId, query) => {
                const caughtUp = await hub.getMessages(id, query)
                hub.messages.push(...rows(601, 900))
                hub.epoch = epoch
                ingestIncomingMessages(id, [row(900)])
                return caughtUp
            })
            await reconnect(hub.api, id)
            // The tail reads whole pages back from the latest one.
            expect(shownIds(id)).toEqual(idsOf(rows(mode === 'tail' ? 501 : 581, 900)))
        })

        it('catches up once when no rows arrive during the recovery', async () => {
            const id = sessionId('gap-reader-single-catch-up')
            const hub = createHub(rows(1, 600))
            await syncTailMessages(hub.api, id)
            hub.messages.push(...rows(601, 900))
            hub.getMessages.mockClear()
            await recoverWindowAfterGapResume(hub.api, id)
            expect(hub.getMessages.mock.calls.map(([, query]) => query.afterSeq)).toEqual([600, 800, undefined])
        })

        it('does not leave the recovery to a refresh that is already running', async () => {
            const id = sessionId('gap-reader-running-refresh')
            const hub = createHub(rows(1, 600))
            hub.messages[499] = toolCallRow('r500', 500, 5_000, 'in_progress')
            await readBack(hub.api, id, 1)

            const answer = await hub.getMessages(id, { afterAt: 6_000, afterSeq: 600, epoch: 1, limit: 200 })
            const refresh = deferred<MessagesResponse>()
            hub.getMessages.mockImplementationOnce(() => refresh.promise)
            const refreshing = syncTailMessages(hub.api, id)
            hub.messages[499] = toolCallRow('r500', 500, 5_000, 'completed')
            const recovering = recoverWindowAfterGapResume(hub.api, id)
            refresh.resolve(answer)
            await Promise.all([refreshing, recovering])

            expect(getMessageWindowState(id).messages.find((message) => message.id === 'r500')).toEqual(hub.messages[499])
            expect(getMessageWindowState(id).pendingGapRecovery).toBe(false)
        })

        it('still recovers after the return to the tail if the first attempt failed', async () => {
            const id = sessionId('gap-reader-returns-failed-recovery')
            const hub = createHub(rows(1, 600))
            hub.messages[499] = toolCallRow('r500', 500, 5_000, 'in_progress')
            await readBack(hub.api, id, 1)

            hub.messages[499] = toolCallRow('r500', 500, 5_000, 'completed')
            hub.getMessages.mockRejectedValueOnce(new Error('offline'))
            await recoverWindowAfterGapResume(hub.api, id)
            await returnToTail(hub.api, id)

            expect(getMessageWindowState(id).messages.find((message) => message.id === 'r500')).toEqual(hub.messages[499])
        })

        it('stops when the hub never sends the rows before its latest page', async () => {
            const id = sessionId('gap-reader-inconsistent-hub')
            const hub = createHub(rows(1, 600))
            await readBack(hub.api, id, 0)
            const caughtUp = await hub.getMessages(id, { afterAt: 6_000, afterSeq: 600, epoch: 1, limit: 200 })
            const latest = latestResponse(rows(701, 900), { hasMore: true, nextBeforeAt: 7_010, nextBeforeSeq: 701 })
            hub.getMessages.mockClear()
            hub.getMessages.mockImplementation(async (_sessionId, query) => query.afterAt != null ? caughtUp : latest)
            await recoverWindowAfterGapResume(hub.api, id)
            expect(hub.getMessages).toHaveBeenCalledTimes(4)
            expect(getMessageWindowState(id).isSyncingTail).toBe(false)
        })

        it('stops asking again when rows are stored late during every request', async () => {
            const id = sessionId('gap-reader-constant-late-rows')
            const hub = createHub(rows(1, 600))
            await readBack(hub.api, id, 1)
            const read = shownIds(id)
            const answer = hub.getMessages.getMockImplementation()!
            hub.getMessages.mockClear()
            hub.getMessages.mockImplementation(async (session, query) => {
                const calls = hub.getMessages.mock.calls.length
                if (calls <= 20) {
                    hub.messages.push(row(600 + calls, 5_955))
                    hub.epoch += 1
                }
                return answer(session, query)
            })
            await recoverWindowAfterGapResume(hub.api, id)

            expect(hub.getMessages).toHaveBeenCalledTimes(3)
            expect(shownIds(id)).toEqual([...read.slice(0, -5), 'r601', 'r602', 'r603', ...read.slice(-5)])
            expect(getMessageWindowState(id).isSyncingTail).toBe(false)
        })

        it('replaces the window when a rewind follows a row that was stored late', async () => {
            const id = sessionId('gap-reader-late-row-then-rewind')
            const hub = createHub(rows(1, 600))
            await readBack(hub.api, id, 1)
            hub.messages.push(row(601, 5_955))
            hub.epoch = 2
            const answer = hub.getMessages.getMockImplementation()!
            hub.getMessages
                .mockImplementationOnce(async (session, query) => {
                    const page = await answer(session, query)
                    hub.messages = [...rows(1, 590), ...rows(602, 610)]
                    hub.epoch = 3
                    hub.rewriteEpoch = 3
                    return page
                })
                .mockImplementationOnce(answer)
                .mockRejectedValueOnce(new Error('offline'))
            await recoverWindowAfterGapResume(hub.api, id)
            // Nothing from after the rewind joins the messages from before it.
            expect(shownIds(id)).toEqual(idsOf(rows(381, 600)))

            await recoverWindowAfterGapResume(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf([...rows(400, 590), ...rows(602, 610)]))
        })

        it('still catches up after a row was stored late during the refresh of a tool call', async () => {
            const id = sessionId('gap-reader-late-refresh')
            const hub = createHub(rows(1, 600))
            hub.messages[389] = toolCallRow('r390', 390, 3_900, 'in_progress')
            await readBack(hub.api, id, 1)
            hub.getMessageContext.mockImplementationOnce(async (_sessionId, messageId) => {
                hub.messages.push(row(601, 5_955))
                hub.epoch = 2
                return await hub.getMessageContext(id, messageId)
            })
            await reconnect(hub.api, id)

            hub.messages.push(...rows(602, 700))
            await reconnect(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf([
                ...rows(381, 595), row(601), ...rows(596, 600), ...rows(602, 700)
            ]))
        })

        it.each([
            { name: 'its newest rows were trimmed', pages: 5 },
            { name: 'it reaches the tail', pages: 1 }
        ])('replaces the window after a missed rewind when $name', async ({ pages }) => {
            const id = sessionId(`gap-reader-rewind-${pages}`)
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, pages)

            hub.messages = hub.messages.slice(0, 1_390)
            hub.epoch = 2
            hub.rewriteEpoch = 2
            await reconnect(hub.api, id)

            expect(shownIds(id)).toEqual(idsOf(rows(1_191, 1_390)))
        })

        it('replaces the window if its reset failed before the reader scrolled back again', async () => {
            const id = sessionId('gap-reader-failed-reset')
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, 5)
            hub.getMessages.mockRejectedValueOnce(new Error('offline'))
            await returnToTail(hub.api, id)
            hub.messages.push(row(1_401))
            ingestIncomingMessages(id, [row(1_401)])
            setMessageViewMode(id, 'history')
            expect(await fetchOlderMessages(hub.api, id)).toMatchObject({ kind: 'applied' })

            await reconnect(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf(rows(1_202, 1_401)))
        })

        it('looks for a rewind again when another gap ends during the check', async () => {
            const id = sessionId('gap-reader-second-gap')
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, 5)
            const beforeRewind = await hub.getMessages(id, { limit: 200 })
            const check = deferred<MessagesResponse>()
            hub.getMessages.mockImplementationOnce(() => check.promise)
            const first = recoverWindowAfterGapResume(hub.api, id)

            hub.messages = hub.messages.slice(0, 1_390)
            hub.epoch = 2
            hub.rewriteEpoch = 2
            const second = recoverWindowAfterGapResume(hub.api, id)
            check.resolve(beforeRewind)
            await Promise.all([first, second])

            expect(shownIds(id)).toEqual(idsOf(rows(1_191, 1_390)))
        })

        it('lets a reader who had paged to the end page on to the rows of the gap', async () => {
            const id = sessionId('gap-reader-pages-forward')
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, 5)
            await pageToEnd(hub.api, id)
            const held = shownIds(id)
            expect(held.at(-1)).toBe('r1400')
            expect(getMessageWindowState(id)).toMatchObject({ requiresLatestReset: true, hasMoreNewer: false })

            hub.messages.push(...rows(1_401, 1_750))
            await reconnect(hub.api, id)
            expect(shownIds(id)).toEqual(held)
            expect(getMessageWindowState(id)).toMatchObject({ hasMoreNewer: true, isSyncingTail: false })

            await pageToEnd(hub.api, id)
            const shown = shownIds(id)
            expect(shown).toEqual(idsOf(rows(1_750 - shown.length + 1, 1_750)))
        })

        it('does not ask again and again when nothing is newer than a trimmed window', async () => {
            const id = sessionId('gap-reader-at-the-end')
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, 5)
            await pageToEnd(hub.api, id)
            hub.getMessages.mockClear()
            await reconnect(hub.api, id)
            await new Promise((resolve) => setTimeout(resolve, 20))
            expect(hub.getMessages.mock.calls.length).toBeLessThanOrEqual(2)
        })

        it('leaves no gap when a late row trims the window during the catch-up', async () => {
            const id = sessionId('gap-reader-late-row-trims')
            const waiting = makeUserMessage({
                id: 'prompt', seq: 600, localId: 'sent-prompt', createdAt: 6_000, invokedAt: null
            })
            const hub = createHub([...rows(1, 599), waiting])
            await readBack(hub.api, id, 3)
            expect(shownIds(id)).toEqual([...idsOf(rows(1, 599)), 'prompt'])

            const consumed = { ...waiting, invokedAt: 6_030 }
            hub.messages = [...rows(1, 599), ...rows(601, 602), consumed]
            hub.getMessages.mockImplementationOnce(async (_sessionId, query) => {
                const caughtUp = await hub.getMessages(id, query)
                // It pushes out row 599, and the consumed prompt frees a place.
                hub.messages.push(row(603, 5_955))
                hub.epoch = 2
                ingestIncomingMessages(id, [row(603, 5_955)])
                return caughtUp
            })
            await recoverWindowAfterGapResume(hub.api, id)
            const start = [...rows(1, 595), row(603), ...rows(596, 598)]
            expect(shownIds(id)).toEqual(idsOf(start))

            await pageToEnd(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf([...start, row(599), ...rows(601, 602), consumed]).slice(-600))
        })

        it('moves a prompt that was answered during the gap to its place in the chat', async () => {
            const id = sessionId('gap-reader-answered-prompt')
            const hub = createHub(rows(1, 1_400))
            const prompt = makeUserMessage({ id: 'prompt', seq: 1_401, localId: 'prompt-local', createdAt: 14_010, invokedAt: null })
            hub.messages.push(prompt)
            await readBack(hub.api, id, 5)
            expect(shownIds(id)).toEqual([...idsOf(rows(381, 1_180)).slice(1), 'prompt'])

            hub.messages = [...hub.messages.filter((message) => message.id !== 'prompt'), ...rows(1_402, 1_500), { ...prompt, invokedAt: 14_205 }]
            await reconnect(hub.api, id)
            expect(shownIds(id)).not.toContain('prompt')

            await pageToEnd(hub.api, id)
            const shown = shownIds(id)
            expect(shown.slice(shown.indexOf('prompt') - 1, shown.indexOf('prompt') + 2)).toEqual(['r1420', 'prompt', 'r1421'])
        })

        it('looks for a rewind again when another gap ends after the catch-up overflowed the window', async () => {
            const id = sessionId('gap-reader-second-gap-overflow')
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, 3)
            hub.messages.push(...rows(1_401, 1_700))
            const answer = hub.getMessages.getMockImplementation()!
            let second: Promise<void> | undefined
            hub.getMessages.mockImplementationOnce(answer).mockImplementationOnce(async (session, query) => {
                const beforeRewind = await answer(session, query)
                hub.messages = hub.messages.slice(0, 1_390)
                hub.epoch = 2
                hub.rewriteEpoch = 2
                second = recoverWindowAfterGapResume(hub.api, id)
                return beforeRewind
            })
            await recoverWindowAfterGapResume(hub.api, id)
            await second

            expect(shownIds(id)).toEqual(idsOf(rows(1_191, 1_390)))
        })

        it('shows the tail to a reader who returns to it during the check', async () => {
            const id = sessionId('gap-reader-returns')
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, 5)
            const checking = reconnect(hub.api, id)
            const returning = returnToTail(hub.api, id)
            await Promise.all([checking, returning])

            expect(shownIds(id)).toEqual(idsOf(rows(1_201, 1_400)))
            expect(getMessageWindowState(id)).toMatchObject({ viewMode: 'tail', requiresLatestReset: false })
        })

        const outsideLatestPage = 790
        const insideLatestPage = 900

        function setCalls(hub: ReturnType<typeof createHub>, status: 'in_progress' | 'completed'): void {
            for (const seq of [outsideLatestPage, insideLatestPage]) {
                hub.messages[seq - 1] = toolCallRow(`r${seq}`, seq, seq * 10, status)
            }
        }

        async function readBackUntilNewMessageTrims(hub: ReturnType<typeof createHub>, id: string): Promise<string[]> {
            await readBack(hub.api, id, 3)
            hub.messages.push(row(1_001))
            ingestIncomingMessages(id, [row(1_001)])
            const held = shownIds(id)
            expect(held).toEqual(idsOf(rows(381, 1_000)))
            return held
        }

        it.each([
            { name: 'drops live messages behind the gap', missed: rows(1_741, 2_000), end: 1_940 },
            { name: 'keeps live messages without a gap before them', missed: rows(1_741, 1_940), end: 1_950 }
        ])('$name when the catch-up overflows the window', async ({ name, missed, end }) => {
            const id = sessionId(`gap-reader-overflow-${name}`)
            const hub = createHub(rows(1, 1_570))
            await readBack(hub.api, id, 1)
            const seen = rows(1_571, 1_740)
            hub.messages.push(...seen)
            ingestIncomingMessages(id, seen)
            expect(shownIds(id)).toEqual(idsOf(rows(1_351, 1_740)))

            hub.messages.push(...missed)
            const next = missed.at(-1)!.seq! + 1
            const live = rows(next, next + 19)
            const answer = hub.getMessages.getMockImplementation()!
            hub.getMessages.mockImplementationOnce(async (session, query) => {
                const page = await answer(session, query)
                hub.messages.push(...live)
                ingestIncomingMessages(id, live)
                return page
            })
            await reconnect(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf(rows(1_351, end)))

            await returnToTail(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf(rows(next - 180, next + 19)))
        })

        it('ends a trimmed window at the gap when the catch-up failed', async () => {
            const id = sessionId('gap-reader-overflow-failed-catch-up')
            const hub = createHub(rows(1, 1_570))
            await readBack(hub.api, id, 1)
            const seen = rows(1_571, 1_740)
            hub.messages.push(...seen)
            ingestIncomingMessages(id, seen)

            hub.messages.push(...rows(1_741, 2_000))
            hub.getMessages.mockImplementationOnce(async () => {
                const live = rows(2_001, 2_250)
                hub.messages.push(...live)
                ingestIncomingMessages(id, live)
                throw new Error('offline')
            })
            await recoverWindowAfterGapResume(hub.api, id)
            await syncTailMessages(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf(rows(1_351, 1_740)))

            await fetchNewerMessages(hub.api, id)
            expect(shownIds(id).slice(-200)).toEqual(idsOf(rows(1_741, 1_940)))
        })

        it('keeps the caught-up rows and prompts of a trimmed window when the latest page fails', async () => {
            const id = sessionId('gap-reader-overflow-failed-latest')
            const hub = createHub(rows(1, 1_570))
            await readBack(hub.api, id, 1)
            const seen = rows(1_571, 1_740)
            hub.messages.push(...seen)
            ingestIncomingMessages(id, seen)

            hub.messages.push(...rows(1_741, 2_000))
            const answer = hub.getMessages.getMockImplementation()!
            hub.getMessages.mockImplementationOnce(async (session, query) => {
                const page = await answer(session, query)
                const live = [...rows(2_001, 2_020), makeUserMessage({
                    id: 'waiting', seq: 2_021, localId: 'sent-waiting', createdAt: 20_210, invokedAt: null
                })]
                hub.messages.push(...live)
                ingestIncomingMessages(id, live)
                return page
            }).mockRejectedValueOnce(new Error('offline'))
            await recoverWindowAfterGapResume(hub.api, id)
            const held = [...idsOf(rows(1_351, 1_940)), 'waiting']
            expect(shownIds(id)).toEqual(held)

            await syncTailMessages(hub.api, id)
            expect(shownIds(id)).toEqual(held)
        })

        it('cuts no row for one that was stored late while there is room', async () => {
            const id = sessionId('gap-reader-late-row-with-room')
            const hub = createHub(rows(1, 1_000))
            await readBack(hub.api, id, 3)
            hub.messages.push(row(1_001, 9_955))
            hub.epoch = 2
            await reconnect(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf([...rows(381, 995), row(1_001), ...rows(996, 1_000)]))
            expect(getMessageWindowState(id).requiresLatestReset).toBe(false)
        })

        it('shows the tail to a reader who returns to it after the catch-up overflowed the window', async () => {
            const id = sessionId('gap-reader-returns-overflow')
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, 3)
            hub.messages.push(...rows(1_401, 1_700))
            const recovering = recoverWindowAfterGapResume(hub.api, id)
            ingestIncomingMessages(id, rows(1_700, 1_700))
            expect(getMessageWindowState(id).requiresLatestReset).toBe(true)
            setMessageViewMode(id, 'tail')
            await recovering

            expect(shownIds(id)).toEqual(idsOf(rows(1_501, 1_700)))
        })

        it('shows live messages from before and after the return to the tail during the check', async () => {
            const id = sessionId('gap-reader-returns-live-messages')
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, 3)
            hub.messages.push(...rows(1_401, 1_700))
            const answer = hub.getMessages.getMockImplementation()!
            let returning: Promise<void> | undefined
            hub.getMessages.mockImplementationOnce(answer).mockImplementationOnce(async (session, query) => {
                const beforeMessages = await answer(session, query)
                hub.messages.push(row(1_701))
                ingestIncomingMessages(id, [row(1_701)])
                returning = returnToTail(hub.api, id)
                hub.messages.push(row(1_702))
                ingestIncomingMessages(id, [row(1_702)])
                return beforeMessages
            })
            await recoverWindowAfterGapResume(hub.api, id)
            await returning

            expect(shownIds(id)).toEqual(idsOf(rows(1_503, 1_702)))
        })

        it('shows the tail to a reader who returns to it during a check that fails', async () => {
            const id = sessionId('gap-reader-returns-failed-check')
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, 3)
            hub.messages.push(...rows(1_401, 1_700))
            const answer = hub.getMessages.getMockImplementation()!
            let returning: Promise<void> | undefined
            hub.getMessages.mockImplementationOnce(answer).mockImplementationOnce(async () => {
                returning = returnToTail(hub.api, id)
                throw new Error('offline')
            })
            await recoverWindowAfterGapResume(hub.api, id)
            await returning

            expect(shownIds(id)).toEqual(idsOf(rows(1_501, 1_700)))
        })

        it('shows the tail to a reader who returns to it during a catch-up, even if they scroll up again', async () => {
            const id = sessionId('gap-reader-returns-and-leaves')
            const hub = createHub(rows(1, 1_400))
            await readBack(hub.api, id, 3)
            hub.messages.push(...rows(1_401, 1_450))
            const answer = await hub.getMessages(id, { afterAt: 14_000, afterSeq: 1_400, epoch: 1, limit: 200 })
            const catchUp = deferred<MessagesResponse>()
            const shown = new Set<string>()
            const sendLatest = hub.getMessages.getMockImplementation()!
            hub.getMessages.mockImplementationOnce(() => catchUp.promise).mockImplementationOnce((session, query) => {
                shownIds(id).forEach((messageId) => shown.add(messageId))
                return sendLatest(session, query)
            })
            const recovering = recoverWindowAfterGapResume(hub.api, id)
            ingestIncomingMessages(id, [row(1_450)])
            const returning = returnToTail(hub.api, id)
            setMessageViewMode(id, 'history')
            catchUp.resolve(answer)
            await Promise.all([recovering, returning])

            expect(shown.has('r1401')).toBe(false)
            expect(shownIds(id)).toEqual(idsOf(rows(1_251, 1_450)))
            expect(getMessageWindowState(id)).toMatchObject({ requiresLatestReset: false, isSyncingTail: false })
        })

        const prompt = makeUserMessage({
            id: 'prompt', seq: 1_001, localId: 'sent-prompt', createdAt: 10_010, invokedAt: null
        })
        const nextPrompt = makeUserMessage({
            id: 'next-prompt', seq: 1_002, localId: 'sent-next-prompt', createdAt: 10_020, invokedAt: null
        })

        async function readBackWithPrompts(hub: ReturnType<typeof createHub>, id: string): Promise<void> {
            await readBack(hub.api, id, 3)
            hub.messages.push(row(1_003))
            ingestIncomingMessages(id, [row(1_003)])
            expect(shownIds(id)).toEqual([...idsOf(rows(383, 1_000)), 'prompt', 'next-prompt'])
        }

        it.each([
            { name: 'live', learn: (_api: ApiClient, id: string) => markMessagesConsumed(id, ['sent-prompt'], 10_040) },
            { name: 'after the gap', learn: reconnect }
        ])('leaves a consumed prompt to the tail when a trimmed window learns of it $name', async ({ name, learn }) => {
            const id = sessionId(`gap-reader-consumed-prompt-${name}`)
            const hub = createHub([...rows(1, 1_000), prompt, nextPrompt])
            await readBackWithPrompts(hub, id)

            const consumed = { ...prompt, invokedAt: 10_040 }
            hub.messages = [...rows(1, 1_000), nextPrompt, row(1_003), consumed, row(1_005)]
            await learn(hub.api, id)
            // The prompt left a free place for an answer or the edit of a trimmed row.
            ingestIncomingMessages(id, [row(1_003)])
            ingestIncomingMessages(id, [row(1_005)])
            expect(shownIds(id)).toEqual([...idsOf(rows(383, 1_000)), 'next-prompt'])

            await returnToTail(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf([
                ...rows(805, 1_000), nextPrompt, row(1_003), consumed, row(1_005)
            ]))
        })

        it('leaves a consumed prompt to the tail that the hub has not returned yet', async () => {
            const id = sessionId('gap-reader-own-prompt')
            const hub = createHub(rows(1, 1_000))
            await readBackUntilNewMessageTrims(hub, id)
            appendOptimisticMessage(id, makeUserMessage({
                id: 'own', localId: 'own', createdAt: 10_020, invokedAt: null, status: 'queued'
            }))
            expect(shownIds(id)).toEqual([...idsOf(rows(381, 1_000)), 'own'])
            markMessagesConsumed(id, ['own'], 10_030)
            expect(shownIds(id)).toEqual(idsOf(rows(381, 1_000)))
        })

        it('does not queue a consumed prompt again when the check was answered before', async () => {
            const id = sessionId('gap-reader-stale-prompt')
            const hub = createHub([...rows(1, 1_000), prompt, nextPrompt])
            await readBackWithPrompts(hub, id)
            const beforeConsumption = await hub.getMessages(id, { limit: 200 })
            const check = deferred<MessagesResponse>()
            hub.getMessages.mockImplementationOnce(() => check.promise)
            const recovering = recoverWindowAfterGapResume(hub.api, id)
            markMessagesConsumed(id, ['sent-prompt'], 10_040)
            check.resolve(beforeConsumption)
            await recovering

            expect(shownIds(id)).toEqual([...idsOf(rows(383, 1_000)), 'next-prompt'])
        })

        it('does not queue a consumed prompt again when the check returns its stored row', async () => {
            const id = sessionId('gap-reader-stale-own-prompt')
            const hub = createHub(rows(1, 1_000))
            await readBackUntilNewMessageTrims(hub, id)
            appendOptimisticMessage(id, makeUserMessage({
                id: 'sent-prompt', localId: 'sent-prompt', createdAt: 10_010, invokedAt: null, status: 'queued'
            }))
            const held = shownIds(id)
            hub.messages.push(prompt)
            const beforeConsumption = await hub.getMessages(id, { limit: 200 })
            const check = deferred<MessagesResponse>()
            hub.getMessages.mockImplementationOnce(() => check.promise)
            const recovering = recoverWindowAfterGapResume(hub.api, id)
            markMessagesConsumed(id, ['sent-prompt'], 10_040)
            check.resolve(beforeConsumption)
            await recovering

            expect(shownIds(id)).toEqual(held.slice(0, -1))
        })

        it('does not bring back rows that a trimmed window dropped as superseded', async () => {
            const id = sessionId('gap-reader-superseded')
            const hub = createHub(rows(1, 1_000))
            for (const seq of [900, 901, 902]) {
                hub.messages[seq - 1] = makeReasoningMessage(`r${seq}`, 'thought', seq, seq * 10, seq < 902)
            }
            await readBack(hub.api, id, 3)
            hub.messages.push(row(1_001))
            ingestIncomingMessages(id, [row(1_001)])
            const held = shownIds(id)
            expect(held).toEqual(idsOf([...rows(381, 899), ...rows(902, 1_000)]))

            await reconnect(hub.api, id)
            expect(shownIds(id)).toEqual(held)
        })

        it('still shows live messages below a search result, but no others after a gap', async () => {
            const id = sessionId('gap-reader-search-result')
            const hub = createHub(rows(1, 600))
            expect(await loadMessageContext(hub.api, id, 'r500')).toBe(true)
            hub.messages.push(row(601))
            ingestIncomingMessages(id, [row(601)])
            expect(shownIds(id)).toEqual(['r500', 'r601'])

            await reconnect(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf([...rows(402, 500), row(601)]))
        })

        it('refreshes tool calls and prompts of a window that lost its newest rows', async () => {
            const id = sessionId('gap-reader-refresh')
            const hub = createHub(rows(1, 1_000))
            setCalls(hub, 'in_progress')
            const held = await readBackUntilNewMessageTrims(hub, id)

            setCalls(hub, 'completed')
            hub.messages.push(makeUserMessage({
                id: 'prompt', seq: 1_002, localId: 'sent-prompt', createdAt: 10_020, invokedAt: null
            }))
            await reconnect(hub.api, id)

            const shown = getMessageWindowState(id).messages
            expect(idsOf(shown)).toEqual([...held, 'prompt'])
            for (const seq of [outsideLatestPage, insideLatestPage]) {
                expect(shown.find((message) => message.seq === seq)).toEqual(hub.messages[seq - 1])
            }
            expect(hub.getMessageContext).toHaveBeenCalledWith(id, `r${outsideLatestPage}`)
        })

        it.each(['stays there', 'scrolls up again'])('shows the tail to a reader who returns to it while tool calls are refreshed and %s', async (then) => {
            const id = sessionId(`gap-reader-returns-refresh-${then}`)
            const hub = createHub(rows(1, 1_000))
            for (const seq of [600, 700, 790]) {
                hub.messages[seq - 1] = toolCallRow(`r${seq}`, seq, seq * 10, 'in_progress')
            }
            await readBack(hub.api, id, 3)
            // Overflows during the recovery, which then still refreshes the calls.
            hub.messages.push(...rows(1_001, 1_300))
            const context = deferred<MessageContextResponse>()
            hub.getMessageContext.mockImplementationOnce(() => context.promise)
            const recovering = recoverWindowAfterGapResume(hub.api, id)
            await vi.waitFor(() => expect(hub.getMessageContext).toHaveBeenCalledTimes(1))
            const returning = returnToTail(hub.api, id)
            if (then === 'scrolls up again') setMessageViewMode(id, 'history')
            context.resolve((await hub.getMessageContext(id, 'r790'))!)
            await Promise.all([recovering, returning])

            expect(shownIds(id)).toEqual(idsOf(rows(1_101, 1_300)))
            expect(getMessageWindowState(id)).toMatchObject({ requiresLatestReset: false, pendingGapRecovery: false })
            expect(hub.getMessageContext).toHaveBeenCalledTimes(2)
        })

        it('keeps the window when a live message arrives while a tool call is refreshed', async () => {
            const id = sessionId('gap-reader-trimmed-call')
            const hub = createHub(rows(1, 1_400))
            hub.messages[1_099] = toolCallRow('r1100', 1_100, 11_000, 'in_progress')
            await readBack(hub.api, id, 5)
            hub.getMessageContext.mockImplementationOnce(async (_sessionId, messageId) => {
                ingestIncomingMessages(id, [row(1_401)])
                return await hub.getMessageContext(id, messageId)
            })
            await reconnect(hub.api, id)
            expect(shownIds(id)).toEqual(idsOf(rows(381, 1_180)))
        })

        it('keeps a tool call that completes live while it is refreshed', async () => {
            const id = sessionId('gap-reader-live-refresh')
            const hub = createHub(rows(1, 600))
            hub.messages[389] = toolCallRow('r390', 390, 3_900, 'in_progress')
            await readBack(hub.api, id, 1)
            const completed = toolCallRow('r390', 390, 3_900, 'completed')
            hub.getMessageContext.mockImplementationOnce(async (_sessionId, messageId) => {
                const beforeChange = await hub.getMessageContext(id, messageId)
                ingestIncomingMessages(id, [completed])
                return beforeChange
            })
            await recoverWindowAfterGapResume(hub.api, id)
            expect(getMessageWindowState(id).messages.find((message) => message.id === 'r390')).toEqual(completed)
        })

        it('keeps a tool call that completes live during the check', async () => {
            const id = sessionId('gap-reader-live-change')
            const hub = createHub(rows(1, 1_000))
            setCalls(hub, 'in_progress')
            await readBackUntilNewMessageTrims(hub, id)
            const beforeChange = await hub.getMessages(id, { limit: 200 })
            const check = deferred<MessagesResponse>()
            hub.getMessages.mockImplementationOnce(() => check.promise)
            const recovering = recoverWindowAfterGapResume(hub.api, id)

            setCalls(hub, 'completed')
            const completed = hub.messages[insideLatestPage - 1]!
            ingestIncomingMessages(id, [completed])
            check.resolve(beforeChange)
            await recovering

            expect(getMessageWindowState(id).messages.find((message) => message.id === completed.id)).toEqual(completed)
        })
    })

    it('bounds retained inactive windows using LRU eviction while protecting active or unconfirmed ones', () => {
        vi.useFakeTimers()
        try {
            const ids = Array.from({ length: MAX_RETAINED_INACTIVE_WINDOWS + 4 }, (_, index) => sessionId(`lru-${index}`))
            const protectedSendingId = ids[0]!
            const protectedLockedId = ids[1]!
            const protectedSubscribedId = ids[2]!
            const evictableOldestId = ids[3]!

            ingestIncomingMessages(protectedSendingId, [
                makeUserMessage({ id: 'opt-1', localId: 'loc-1', status: 'sending', createdAt: 100, invokedAt: null })
            ])
            ingestIncomingMessages(protectedLockedId, [
                makeUserMessage({ id: 'msg-locked', seq: 1, createdAt: 200, invokedAt: 200 })
            ])
            setMessageWindowTargetLock(protectedLockedId, true)

            const unsubscribeActive = subscribeMessageWindow(protectedSubscribedId, () => {})
            ingestIncomingMessages(protectedSubscribedId, [
                makeUserMessage({ id: 'msg-sub', seq: 1, createdAt: 300, invokedAt: 300 })
            ])

            for (let i = 3; i < ids.length; i += 1) {
                const id = ids[i]!
                ingestIncomingMessages(id, [
                    makeUserMessage({ id: `msg-${i}`, seq: 1, createdAt: (i + 1) * 1_000, invokedAt: (i + 1) * 1_000 })
                ])
            }

            vi.advanceTimersByTime(300)

            // Protected windows must survive even though they are oldest.
            expect(getMessageWindowState(protectedSendingId).messages).toHaveLength(1)
            expect(getMessageWindowState(protectedLockedId).messages).toHaveLength(1)
            expect(getMessageWindowState(protectedSubscribedId).messages).toHaveLength(1)

            // Wait until the newest sessions settle so evictableOldestId (ids[3]) was evicted
            // once inactive count exceeded MAX_RETAINED_INACTIVE_WINDOWS.
            // Note: calling getMessageWindowState(evictableOldestId) re-creates an empty shell,
            // so verify both in-memory emptiness and sessionStorage cleanup.
            expect(sessionStorage.getItem(`hapi:message-window:v2:${evictableOldestId}`)).toBeNull()
            expect(getMessageWindowState(evictableOldestId).messages).toEqual([])
            expect(getMessageWindowState(ids.at(-1)!).messages).toHaveLength(1)

            unsubscribeActive()
            setMessageWindowTargetLock(protectedLockedId, false)
        } finally {
            vi.useRealTimers()
        }
    })

    it('preserves unhydrated persisted windows containing unconfirmed or failed messages across reload pruning', () => {
        vi.useFakeTimers()
        try {
            const unhydratedFailedId = sessionId('reload-failed')
            const unhydratedIndeterminateId = sessionId('reload-indeterminate')
            const unhydratedEvictableId = sessionId('reload-evictable')
            const failedKey = `hapi:message-window:v2:${unhydratedFailedId}`
            const indeterminateKey = `hapi:message-window:v2:${unhydratedIndeterminateId}`
            const evictableKey = `hapi:message-window:v2:${unhydratedEvictableId}`

            sessionStorage.setItem(failedKey, JSON.stringify({
                messages: [
                    makeUserMessage({ id: 'opt-reload', localId: 'loc-reload', status: 'failed', createdAt: 100, invokedAt: null })
                ],
                hasMore: false,
                oldestPositionAt: 100,
                oldestPositionSeq: 1,
                newestPositionAt: 100,
                newestPositionSeq: 1,
                contextNewestAt: null,
                contextNewestSeq: null,
                epoch: 1,
                requiresLatestReset: false
            }))
            sessionStorage.setItem(indeterminateKey, JSON.stringify({
                messages: [
                    {
                        ...makeUserMessage({ id: 'opt-indet', localId: 'loc-indet', createdAt: 150, invokedAt: null }),
                        deliveryState: 'indeterminate'
                    }
                ],
                hasMore: false,
                oldestPositionAt: 150,
                oldestPositionSeq: 1,
                newestPositionAt: 150,
                newestPositionSeq: 1,
                contextNewestAt: null,
                contextNewestSeq: null,
                epoch: 1,
                requiresLatestReset: false
            }))
            sessionStorage.setItem(evictableKey, JSON.stringify({
                messages: [
                    makeUserMessage({ id: 'msg-reload-old', seq: 1, createdAt: 200, invokedAt: 200 })
                ],
                hasMore: false,
                oldestPositionAt: 200,
                oldestPositionSeq: 1,
                newestPositionAt: 200,
                newestPositionSeq: 1,
                contextNewestAt: null,
                contextNewestSeq: null,
                epoch: 1,
                requiresLatestReset: false
            }))

            for (let i = 0; i < MAX_RETAINED_INACTIVE_WINDOWS + 2; i += 1) {
                const id = sessionId(`reload-new-${i}`)
                ingestIncomingMessages(id, [
                    makeUserMessage({ id: `msg-new-${i}`, seq: 1, createdAt: (i + 1) * 1_000, invokedAt: (i + 1) * 1_000 })
                ])
            }

            vi.advanceTimersByTime(300)

            expect(sessionStorage.getItem(evictableKey)).toBeNull()
            expect(sessionStorage.getItem(failedKey)).not.toBeNull()
            expect(sessionStorage.getItem(indeterminateKey)).not.toBeNull()
            expect(getMessageWindowState(unhydratedFailedId).messages).toHaveLength(1)
            expect(getMessageWindowState(unhydratedIndeterminateId).messages).toHaveLength(1)
        } finally {
            vi.useRealTimers()
        }
    })

    it('rejects a stale tail response even after the session is evicted and recreated', async () => {
        const targetId = sessionId('evict-gen-floor')
        const staleResponse = deferred<MessagesResponse>()
        const freshMessage = makeUserMessage({ id: 'fresh-msg', seq: 2, createdAt: 2_000, invokedAt: 2_000 })
        const obsoleteMessage = makeUserMessage({ id: 'obsolete-rewound', seq: 1, createdAt: 1_000, invokedAt: 1_000 })

        let calls = 0
        const api = createApi(async () => {
            calls += 1
            if (calls === 1) {
                return staleResponse.promise
            }
            return latestResponse([freshMessage], { epoch: 2 })
        })

        // Start a tail sync that remains in flight, invalidate it, then evict targetId under LRU pressure.
        const firstSync = syncTailMessages(api, targetId)
        clearMessageWindow(targetId)

        for (let i = 0; i < MAX_RETAINED_INACTIVE_WINDOWS + 2; i += 1) {
            const fillerId = sessionId(`evict-filler-${i}`)
            ingestIncomingMessages(fillerId, [
                makeUserMessage({ id: `filler-msg-${i}`, seq: 1, createdAt: (i + 1) * 1_000, invokedAt: (i + 1) * 1_000 })
            ])
        }

        // Recreate targetId after eviction and load fresh state.
        await syncTailMessages(api, targetId)
        expect(getMessageWindowState(targetId).messages.map((m) => m.id)).toEqual(['fresh-msg'])

        // Late completion of the pre-eviction request must not overwrite or merge obsolete rows.
        staleResponse.resolve(latestResponse([obsoleteMessage], { epoch: 1 }))
        await firstSync

        expect(getMessageWindowState(targetId).messages.map((m) => m.id)).toEqual(['fresh-msg'])
    })

    it('does not parse unhydrated sessionStorage payloads when inactive storage count is within the limit', () => {
        vi.useFakeTimers()
        const parseSpy = vi.spyOn(JSON, 'parse')
        try {
            const unhydratedId = sessionId('unhydrated-under-limit')
            sessionStorage.setItem(`hapi:message-window:v2:${unhydratedId}`, JSON.stringify({
                messages: [makeUserMessage({ id: 'msg-unhydrated', seq: 1, createdAt: 100, invokedAt: 100 })],
                hasMore: false,
                oldestPositionAt: 100,
                oldestPositionSeq: 1,
                newestPositionAt: 100,
                newestPositionSeq: 1,
                contextNewestAt: null,
                contextNewestSeq: null,
                epoch: 1,
                requiresLatestReset: false
            }))

            parseSpy.mockClear()

            const activeId = sessionId('active-under-limit')
            ingestIncomingMessages(activeId, [
                makeUserMessage({ id: 'msg-active', seq: 1, createdAt: 200, invokedAt: 200 })
            ])

            vi.advanceTimersByTime(300)

            expect(parseSpy).not.toHaveBeenCalled()
            expect(sessionStorage.getItem(`hapi:message-window:v2:${unhydratedId}`)).not.toBeNull()
        } finally {
            parseSpy.mockRestore()
            vi.useRealTimers()
        }
    })
})

describe('live events while a page request is in flight', () => {
    const row = (seq: number) => makeAgentMessage({ id: `row-${seq}`, seq, at: seq * 1_000 })
    const range = (from: number, to: number) =>
        Array.from({ length: Math.max(0, to - from + 1) }, (_, index) => row(from + index))
    const editedRow = (seq: number): DecryptedMessage => ({
        ...row(seq),
        content: { role: 'agent', content: { type: 'text', text: `row-${seq}-edited` } }
    })
    const queuedPrompt = () => makeUserMessage({
        id: 'prompt',
        localId: 'prompt-local',
        seq: 50,
        createdAt: 50_000,
        invokedAt: null,
        status: 'queued'
    })
    const promptEcho = (steered = false): DecryptedMessage => ({
        ...queuedPrompt(),
        invokedAt: 55_000,
        status: 'sent',
        ...(steered ? { steered: true } : {})
    })
    const textOf = (message: DecryptedMessage | undefined): unknown => {
        const content = message?.content as { content?: { text?: unknown } } | undefined
        return content?.content?.text
    }
    const heldIds = (id: string) => getMessageWindowState(id).messages.map((message) => message.id)

    type RequestKind =
        | 'older page'
        | 'newer page'
        | 'context jump'
        | 'tail catch-up'
        | 'latest replacement'
    type MessagesMock = ApiClient['getMessages'] & {
        mockImplementationOnce(implementation: () => Promise<MessagesResponse>): unknown
        mockResolvedValueOnce(value: MessagesResponse): unknown
    }
    type LiveEvent =
        | 'new row past the head'
        | 'edit of a listed row'
        | 'prompt consumed via ingestIncomingMessages'
        | 'prompt consumed via markMessagesConsumed'
        | 'prompt consumed steered'

    /** The row the response under test also lists, per request kind. */
    const listedRow: Record<RequestKind, number> = {
        'older page': 5,
        'newer page': 30,
        'context jump': 15,
        'tail catch-up': 42,
        'latest replacement': 30
    }

    /**
     * A hub holding rows 1..head plus consumed prompt echoes, answering
     * before/after pages by position.
     */
    function createMatrixApi(server: { head: number; extra: DecryptedMessage[]; editedSeq?: number }) {
        const byPosition = (left: DecryptedMessage, right: DecryptedMessage) =>
            (left.invokedAt ?? left.createdAt) - (right.invokedAt ?? right.createdAt)
        const withEdits = (rows: DecryptedMessage[]) => rows.map((message) => {
            if (server.editedSeq != null && message.id === `row-${server.editedSeq}`) {
                return { ...message, content: { role: 'agent', content: { type: 'text', text: `row-${server.editedSeq}-edited` } } } as DecryptedMessage
            }
            return message
        })
        const rowsAfter = (seq: number) => withEdits([
            ...range(seq + 1, server.head),
            ...server.extra.filter((message) => (message.seq ?? 0) > seq)
        ]).sort(byPosition)
        const rowsBefore = (seq: number) => withEdits(range(1, Math.min(server.head, seq - 1)))
        const getMessages = vi.fn(async (_id: string, query: {
            afterAt?: number | null
            afterSeq?: number | null
            beforeAt?: number | null
            beforeSeq?: number | null
            limit?: number
        }) => {
            const limit = query.limit ?? 200
            if (query.afterSeq != null) {
                const rows = rowsAfter(query.afterSeq)
                const pageRows = rows.slice(0, limit)
                const last = pageRows.at(-1)
                return afterResponse(pageRows, {
                    hasMore: rows.length > pageRows.length,
                    nextAfterAt: last ? last.invokedAt ?? last.createdAt : query.afterAt ?? query.afterSeq * 1_000,
                    nextAfterSeq: last ? last.seq! : query.afterSeq,
                    snapshotHeadAt: server.head * 1_000,
                    snapshotHeadSeq: server.head
                })
            }
            if (query.beforeSeq == null) {
                const all = withEdits([...range(21, server.head), ...server.extra]).sort(byPosition)
                const pageRows = all.slice(-limit)
                return latestResponse(pageRows, { epoch: 0, hasMore: false })
            }
            const rows = rowsBefore(query.beforeSeq)
            return beforeResponse(rows, {
                epoch: 0,
                hasMore: false,
                nextBeforeAt: null,
                nextBeforeSeq: null
            })
        })
        return { api: createApi(getMessages), getMessages }
    }

    /** A context window holding rows 10..20 with a forward gap to the head. */
    async function openGapWindow(id: string, getMessages: ApiClient['getMessages']) {
        const api = createApi(getMessages)
        api.getMessageContext = vi.fn(async () => contextResponse(range(10, 20), {
            epoch: 0,
            hasMore: true,
            nextBeforeAt: 9_000,
            nextBeforeSeq: 9,
            snapshotHeadAt: 40_000,
            snapshotHeadSeq: 40,
            targetMessageId: 'row-15'
        }))
        await loadMessageContext(api, id, 'row-15')
        expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
        return api
    }

    /** A tail window over rows 30..40 with older history still unloaded. */
    async function openShortTailWindow(id: string, getMessages: MessagesMock) {
        getMessages.mockResolvedValueOnce(latestResponse(range(30, 40), {
            epoch: 0,
            hasMore: true,
            nextBeforeAt: 29_000,
            nextBeforeSeq: 29,
            snapshotHeadAt: 40_000,
            snapshotHeadSeq: 40
        }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)
        return api
    }

    /** A tail window holding every row 1..40. */
    async function openFullTailWindow(id: string, getMessages: MessagesMock) {
        getMessages.mockResolvedValueOnce(latestResponse(range(1, 40), {
            epoch: 0,
            hasMore: false,
            nextBeforeAt: null,
            nextBeforeSeq: null,
            snapshotHeadAt: 40_000,
            snapshotHeadSeq: 40
        }))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)
        return api
    }

    async function runRequest(
        kind: RequestKind,
        id: string,
        api: ApiClient,
        getMessages: MessagesMock,
        live: () => void,
        options: { withPrompt?: boolean } = {}
    ): Promise<void> {
        if (kind === 'older page') {
            const page = deferred<MessagesResponse>()
            getMessages.mockImplementationOnce(async () => await page.promise)
            const loading = fetchOlderMessages(api, id)
            await vi.waitFor(() => expect(getMessageWindowState(id).isLoadingMore).toBe(true))
            live()
            page.resolve(beforeResponse(range(1, 9), {
                epoch: 0,
                hasMore: false,
                nextBeforeAt: null,
                nextBeforeSeq: null
            }))
            await loading
            return
        }
        if (kind === 'newer page') {
            const page = deferred<MessagesResponse>()
            getMessages.mockImplementationOnce(async () => await page.promise)
            const loading = fetchNewerMessages(api, id)
            await vi.waitFor(() => expect(getMessageWindowState(id).isLoadingMore).toBe(true))
            live()
            // The hub answered before the live event: the prompt it lists is
            // still queued.
            page.resolve(afterResponse(
                [...range(21, 40), ...(options.withPrompt ? [queuedPrompt()] : [])],
                {
                    epoch: 0,
                    hasMore: false,
                    nextAfterAt: 40_000,
                    nextAfterSeq: 40,
                    snapshotHeadAt: 40_000,
                    snapshotHeadSeq: 40
                }
            ))
            await loading
            return
        }
        if (kind === 'context jump') {
            const context = deferred<MessageContextResponse>()
            api.getMessageContext = vi.fn(async () => await context.promise)
            const loading = loadMessageContext(api, id, 'row-15')
            await vi.waitFor(() => expect(api.getMessageContext).toHaveBeenCalledWith(id, 'row-15'))
            live()
            context.resolve(contextResponse(
                [...range(10, 20), ...(options.withPrompt ? [queuedPrompt()] : [])],
                {
                    epoch: 0,
                    hasMore: true,
                    nextBeforeAt: 9_000,
                    nextBeforeSeq: 9,
                    snapshotHeadAt: 40_000,
                    snapshotHeadSeq: 40,
                    targetMessageId: 'row-15'
                }
            ))
            await loading
            return
        }
        if (kind === 'tail catch-up') {
            const page = deferred<MessagesResponse>()
            getMessages.mockImplementationOnce(async () => await page.promise)
            const syncing = syncTailMessages(api, id)
            await vi.waitFor(() => expect(getMessageWindowState(id).isSyncingTail).toBe(true))
            live()
            page.resolve(afterResponse(range(41, 45), {
                epoch: 0,
                hasMore: false,
                nextAfterAt: 45_000,
                nextAfterSeq: 45,
                snapshotHeadAt: 45_000,
                snapshotHeadSeq: 45
            }))
            await syncing
            return
        }
        const page = deferred<MessagesResponse>()
        getMessages.mockImplementationOnce(async () => await page.promise)
        setMessageViewMode(id, 'tail')
        const syncing = syncTailMessages(api, id)
        await vi.waitFor(() => expect(getMessageWindowState(id).isSyncingTail).toBe(true))
        live()
        // The latest replacement covers the newest rows; the prompt it lists
        // is still queued because the snapshot predates the consumption.
        page.resolve(latestResponse(
            [...range(21, 40), ...(options.withPrompt ? [queuedPrompt()] : [])],
            { epoch: 0, hasMore: false }
        ))
        await syncing
    }

    const cells = ([
        'older page',
        'newer page',
        'context jump',
        'tail catch-up',
        'latest replacement'
    ] as const).flatMap((kind): Array<[RequestKind, LiveEvent]> => ([
        'new row past the head',
        'edit of a listed row',
        'prompt consumed via ingestIncomingMessages',
        'prompt consumed via markMessagesConsumed',
        'prompt consumed steered'
    ] as const).map((event) => [kind, event]))

    it.each(cells)('%s × %s', async (kind, event) => {
        const id = sessionId(`matrix-${kind}-${event}`.replace(/\s+/g, '-'))
        const consumed = event.startsWith('prompt consumed')
        const steered = event === 'prompt consumed steered'
        const newRow = event === 'new row past the head'
        // A gap window reaches the head at 40; a catch-up window at 45/46.
        // Everything else sits at 40, plus the live row for that cell.
        const server: { head: number; extra: DecryptedMessage[]; editedSeq?: number } = {
            head: kind === 'tail catch-up' ? (newRow ? 46 : 45) : (newRow ? 41 : 40),
            extra: consumed ? [promptEcho(steered)] : []
        }
        const { api, getMessages } = createMatrixApi(server)
        const live = () => {
            if (event === 'new row past the head') {
                ingestIncomingMessages(id, [row(kind === 'tail catch-up' ? 46 : 41)])
                return
            }
            if (event === 'edit of a listed row') {
                server.editedSeq = listedRow[kind]
                ingestIncomingMessages(id, [editedRow(listedRow[kind])])
                return
            }
            if (event === 'prompt consumed via ingestIncomingMessages') {
                ingestIncomingMessages(id, [promptEcho(false)])
                return
            }
            markMessagesConsumed(id, ['prompt-local'], 55_000, steered)
        }

        if (kind === 'tail catch-up') {
            await openFullTailWindow(id, getMessages)
        } else if (kind === 'context jump') {
            await openShortTailWindow(id, getMessages)
        } else {
            await openGapWindow(id, getMessages)
        }
        if (consumed) {
            ingestIncomingMessages(id, [queuedPrompt()])
            expect(heldIds(id)).toContain('prompt')
        }

        await runRequest(kind, id, api, getMessages, live, { withPrompt: consumed })

        // Rows past the forward cursor wait for paging; a window without a
        // gap has already caught up. A newer page that reaches the head with
        // nothing buffered past its boundary is caught up too.
        const gapKind = kind === 'older page' || kind === 'context jump'
            || (kind === 'newer page' && event !== 'edit of a listed row')
        expect(getMessageWindowState(id).hasMoreNewer).toBe(gapKind)

        for (let guard = 0; guard < 10 && getMessageWindowState(id).hasMoreNewer; guard += 1) {
            await fetchNewerMessages(api, id)
        }
        expect(getMessageWindowState(id).hasMoreNewer).toBe(false)

        const first = kind === 'older page' || kind === 'tail catch-up' ? 1 : kind === 'latest replacement' ? 21 : 10
        const last = kind === 'tail catch-up' ? server.head : newRow ? 41 : 40
        const expectedIds = [
            ...range(first, last).map((message) => message.id),
            ...(consumed ? ['prompt'] : [])
        ]
        expect(heldIds(id)).toEqual(expectedIds)

        if (event === 'edit of a listed row') {
            const held = getMessageWindowState(id).messages.find((message) => message.id === `row-${listedRow[kind]}`)
            // An SSE edit of a row that an older page, a forward page, or a tail
            // catch-up lists can lose to the stale response copy on main as well.
            if (kind === 'context jump' || kind === 'latest replacement') {
                expect(textOf(held)).toBe(`row-${listedRow[kind]}-edited`)
            }
        }
        if (consumed) {
            const prompt = getMessageWindowState(id).messages.find((message) => message.id === 'prompt')
            expect(prompt?.invokedAt).toBe(55_000)
            expect(prompt?.status).not.toBe('queued')
            if (steered) expect(prompt?.steered).toBe(true)
        }
    })

    /** A gap window in which a queued prompt was steered past the cursor. */
    async function steerPastGap(id: string, getMessages: MessagesMock) {
        const api = await openGapWindow(id, getMessages)
        ingestIncomingMessages(id, [queuedPrompt()])
        markMessagesConsumed(id, ['prompt-local'], 55_000, true)
        expect(heldIds(id)).not.toContain('prompt')
        return api
    }

    it('does not bring back a steered prompt that a history reset removed', async () => {
        const id = sessionId('steered-then-reset')
        const { getMessages } = createMatrixApi({ head: 40, extra: [] })
        const api = await steerPastGap(id, getMessages)

        invalidateMessageWindow(id)
        getMessages.mockResolvedValueOnce(latestResponse(range(1, 15), { epoch: 1, hasMore: false }))
        await syncTailMessages(api, id)

        expect(heldIds(id)).toEqual(range(1, 15).map((message) => message.id))
    })

    it('does not glue a steered prompt to a latest page that starts after it', async () => {
        const id = sessionId('steered-before-latest-page')
        const { getMessages } = createMatrixApi({ head: 40, extra: [] })
        const api = await steerPastGap(id, getMessages)

        setMessageViewMode(id, 'tail')
        getMessages.mockResolvedValueOnce(latestResponse(range(100, 120), { epoch: 0, hasMore: true }))
        await syncTailMessages(api, id)

        expect(heldIds(id)).toEqual(range(100, 120).map((message) => message.id))
    })

    it('does not glue a steered prompt to a context that starts after it', async () => {
        const id = sessionId('steered-before-context')
        const { getMessages } = createMatrixApi({ head: 40, extra: [] })
        const api = await steerPastGap(id, getMessages)

        api.getMessageContext = vi.fn(async () => contextResponse(range(100, 120), {
            epoch: 0,
            hasMore: true,
            nextBeforeAt: 99_000,
            nextBeforeSeq: 99,
            snapshotHeadAt: 200_000,
            snapshotHeadSeq: 200,
            targetMessageId: 'row-110'
        }))
        await loadMessageContext(api, id, 'row-110')

        expect(heldIds(id)).toEqual(range(100, 120).map((message) => message.id))
    })

    const requests = {
        'older page': {
            rows: range(1, 9),
            changed: 5,
            load: fetchOlderMessages,
            respond: (getMessages: ReturnType<typeof vi.fn>, _api: ApiClient, rows: Promise<DecryptedMessage[]>) => getMessages
                .mockImplementationOnce(async () => beforeResponse(await rows, {
                    epoch: 0, hasMore: false, nextBeforeAt: null, nextBeforeSeq: null
                }))
        },
        'forward page': {
            rows: range(21, 40),
            changed: 30,
            load: fetchNewerMessages,
            respond: (getMessages: ReturnType<typeof vi.fn>, _api: ApiClient, rows: Promise<DecryptedMessage[]>) => getMessages
                .mockImplementationOnce(async () => afterResponse(await rows, {
                    epoch: 0, hasMore: false, nextAfterAt: 40_000, nextAfterSeq: 40,
                    snapshotHeadAt: 40_000, snapshotHeadSeq: 40
                }))
        },
        'context jump': {
            rows: range(25, 35),
            changed: 30,
            load: (api: ApiClient, id: string) => loadMessageContext(api, id, 'row-28'),
            respond: (_getMessages: ReturnType<typeof vi.fn>, api: ApiClient, rows: Promise<DecryptedMessage[]>) => {
                api.getMessageContext = vi.fn(async () => contextResponse(await rows, {
                    epoch: 0, hasMore: true, nextBeforeAt: 25_000, nextBeforeSeq: 25,
                    snapshotHeadAt: 40_000, snapshotHeadSeq: 40, targetMessageId: 'row-28'
                }))
            }
        }
    }

    describe.each(Object.entries(requests))('%s response older than a live change', (kind, request) => {
        async function loadDuring(event: (id: string) => void, stale: DecryptedMessage): Promise<string> {
            const id = sessionId(`stale-response-${kind}-${expect.getState().currentTestName}`)
            const { api, getMessages } = createMatrixApi({ head: 40, extra: [] })
            await openGapWindow(id, getMessages)
            const rows = deferred<DecryptedMessage[]>()
            request.respond(getMessages, api, rows.promise)
            getMessages.mockClear()
            const loading = request.load(api, id)
            await vi.waitFor(() => expect(getMessageWindowState(id).isLoadingMore).toBe(true))
            event(id)
            rows.resolve(request.rows.map((message) => message.seq === request.changed ? stale : message))
            await loading
            expect(getMessages.mock.calls.length + (vi.isMockFunction(api.getMessageContext)
                ? vi.mocked(api.getMessageContext).mock.calls.length : 0)).toBe(1)
            return id
        }
        const prompt = makeUserMessage({
            id: 'prompt', localId: 'prompt-local', seq: request.changed,
            createdAt: request.changed * 1_000, invokedAt: null, status: 'queued'
        })

        it('keeps the live edit of a listed row', async () => {
            const stale = row(request.changed)
            const edited = editedRow(request.changed)
            const id = await loadDuring((session) => ingestIncomingMessages(session, [edited]), stale)
            expect(textOf(getMessageWindowState(id).messages.find((message) => message.id === stale.id))).toBe(textOf(edited))
        })

        it('keeps a row delivered late with a time inside the page', async () => {
            const late = makeAgentMessage({ id: 'late', seq: 41, at: request.changed * 1_000 + 500 })
            const id = await loadDuring((session) => ingestIncomingMessages(session, [late]), row(request.changed))
            const ids = heldIds(id)
            expect(ids[ids.indexOf('late') - 1]).toBe(`row-${request.changed}`)
        })

        it('places a listed prompt where it was consumed', async () => {
            const invokedAt = request.changed * 1_000 + 500
            const id = await loadDuring((session) => markMessagesConsumed(session, ['prompt-local'], invokedAt), prompt)
            expect(getMessageWindowState(id).messages.find((message) => message.id === 'prompt'))
                .toMatchObject({ invokedAt, status: 'sent' })
        })

        it('leaves a listed prompt consumed past the window to forward paging', async () => {
            const id = await loadDuring((session) => markMessagesConsumed(session, ['prompt-local'], 90_000), {
                ...prompt, id: 'prompt-past'
            })
            expect(heldIds(id)).not.toContain('prompt-past')
            expect(getMessageWindowState(id).hasMoreNewer).toBe(true)
        })
    })

    it('catches up on a last page that lists a prompt sent meanwhile', async () => {
        const id = sessionId('forward-prompt-sent-meanwhile')
        const { api, getMessages } = createMatrixApi({ head: 40, extra: [] })
        await openGapWindow(id, getMessages)
        getMessages.mockImplementationOnce(async () => {
            ingestIncomingMessages(id, [queuedPrompt()])
            return afterResponse([...range(21, 40), queuedPrompt()], {
                epoch: 0, hasMore: false, nextAfterAt: 40_000, nextAfterSeq: 40,
                snapshotHeadAt: 40_000, snapshotHeadSeq: 40
            })
        })
        expect((await fetchNewerMessages(api, id)).kind).toBe('caught-up')
        expect(heldIds(id)).toContain('prompt')
    })

    it('live rows in flight are not reused by the next request and a cancelled request leaves nothing behind', async () => {
        const id = sessionId('inflight-cleared')
        const { api, getMessages } = createMatrixApi({ head: 40, extra: [] })
        await openGapWindow(id, getMessages)

        // First request is cancelled after a live row arrived.
        const first = deferred<MessagesResponse>()
        getMessages.mockImplementationOnce(async () => await first.promise)
        const loading1 = fetchNewerMessages(api, id)
        await vi.waitFor(() => expect(getMessageWindowState(id).isLoadingMore).toBe(true))
        ingestIncomingMessages(id, [{ ...row(30), content: { role: 'agent', content: { type: 'text', text: 'row-30-stale-inflight' } } } as DecryptedMessage])
        cancelOlderMessageLoad(id)
        first.resolve(afterResponse(range(21, 40), {
            epoch: 0, hasMore: false, nextAfterAt: 40_000, nextAfterSeq: 40, snapshotHeadAt: 40_000, snapshotHeadSeq: 40
        }))
        await loading1
        expect(getMessageWindowState(id).isLoadingMore).toBe(false)

        // Next request should not reuse the cancelled request's live row.
        getMessages.mockImplementationOnce(async () => afterResponse(range(21, 40), {
            epoch: 0, hasMore: false, nextAfterAt: 40_000, nextAfterSeq: 40, snapshotHeadAt: 40_000, snapshotHeadSeq: 40
        }))
        await fetchNewerMessages(api, id)

        // The row shown is from the response (no stale in-flight reuse) because
        // there was no live edit during the second request.
        expect(textOf(getMessageWindowState(id).messages.find(m => m.id === 'row-30'))).toBe('row-30')
    })
})

describe('a session stream that connects while a sync is running', () => {
    function row(seq: number, extra: Partial<DecryptedMessage> = {}): DecryptedMessage {
        return { ...makeUserMessage({ id: `r${seq}`, seq, invokedAt: seq * 100, createdAt: seq * 100 }), ...extra }
    }

    /** Reads its rows when it is asked, and can hold the answers back until released. */
    function startHub(stored = 1) {
        const rows = Array.from({ length: stored }, (_, index) => row(index + 1))
        const asked: string[] = []
        const held: Array<() => void> = []
        let holding = false
        let offline = false
        let epoch = 1
        let rewriteEpoch = 1
        let beforeAnswer = () => {}
        const api = createApi(async (_sessionId, query) => {
            beforeAnswer()
            asked.push(query.afterSeq != null ? `after ${query.afterSeq}` : query.beforeSeq != null ? `before ${query.beforeSeq}` : 'latest')
            if (offline) throw new Error('offline')
            const limit = query.limit ?? 200
            const after = query.epoch === epoch && query.afterAt != null ? query.afterAt / 100 : null
            const until = query.untilSeq ?? rows.length
            const head = { epoch, rewriteEpoch, snapshotHeadAt: until * 100, snapshotHeadSeq: until }
            let answer: MessagesResponse
            if (after !== null) {
                const page = rows.slice(after, until).slice(0, limit)
                const end = after + page.length
                answer = afterResponse(page, { ...head, nextAfterAt: end * 100, nextAfterSeq: end, hasMore: end < until })
            } else {
                const page = rows.slice(0, (query.beforeSeq ?? rows.length + 1) - 1).slice(-limit)
                const oldest = page[0]?.seq ?? null
                answer = latestResponse(page, {
                    ...(rows.length > 0 ? head : { epoch, rewriteEpoch, snapshotHeadAt: null, snapshotHeadSeq: null }),
                    reset: query.afterSeq != null,
                    nextBeforeAt: oldest && oldest * 100,
                    nextBeforeSeq: oldest,
                    hasMore: oldest !== null && oldest > 1
                })
            }
            if (holding) await new Promise<void>((resolve) => held.push(resolve))
            return answer
        })
        const store = (count = 1, extra: Partial<DecryptedMessage> = {}) => Array.from({ length: count }, () => {
            rows.push(row(rows.length + 1, extra))
            return rows.at(-1)!
        })
        return {
            api,
            asked,
            store,
            push: (id: string, count = 1, extra: Partial<DecryptedMessage> = {}) => {
                store(count, extra).forEach((message) => ingestIncomingMessages(id, [message]))
            },
            pushWithEachRequest: (id: string, count: number) => {
                beforeAnswer = () => store(count).forEach((message) => ingestIncomingMessages(id, [message]))
            },
            pushChange: (id: string, seq: number, extra: Partial<DecryptedMessage>) => {
                const changed = { ...rows[seq - 1]!, ...extra }
                rows[seq - 1] = changed
                ingestIncomingMessages(id, [changed])
            },
            hold: () => { holding = true },
            answerFirstPage: async () => {
                held.shift()?.()
                await vi.waitFor(() => expect(asked.at(-1)).toMatch(/^after/))
            },
            answerCatchUp: async () => {
                held.shift()?.()
                await vi.waitFor(() => expect(asked.at(-1)).toBe('latest'))
            },
            answerLatest: async () => {
                held.shift()?.()
                await vi.waitFor(() => expect(asked.at(-1)).toMatch(/^before/))
            },
            release: () => {
                holding = false
                held.splice(0).forEach((resolve) => resolve())
            },
            setOffline: (value: boolean) => { offline = value },
            startNewEpoch: () => { rewriteEpoch = ++epoch },
            storeLate: () => { epoch += 1 },
            cancelNewest: (id: string, by: 'id' | 'localId' = 'id') => {
                removeCancelledMessage(id, rows.pop()![by]!)
                rewriteEpoch = ++epoch
            },
            deleteAll: () => {
                rows.length = 0
                rewriteEpoch = ++epoch
            }
        }
    }

    async function openChat(name: string) {
        const id = sessionId(name)
        const hub = startHub()
        await syncTailMessages(hub.api, id)
        return { id, hub }
    }

    function shownSeqs(id: string): Array<number | null> {
        return getMessageWindowState(id).messages.map((message) => message.seq)
    }

    function seqs(from: number, to: number): number[] {
        return Array.from({ length: to - from + 1 }, (_, index) => from + index)
    }

    it('reads again when the running recovery asked for its latest page before', async () => {
        const { id, hub } = await openChat('connect-during-latest-page')
        hub.hold()
        void recoverWindowAfterGapResume(hub.api, id)
        await hub.answerCatchUp()

        // Too late for the page, too early for the stream.
        hub.store()
        const shown = recoverWindowAfterSessionSseConnect(hub.api, id).then(() => shownSeqs(id))
        hub.push(id)
        hub.release()

        expect(await shown).toEqual([1, 2, 3])
        expect(hub.asked).toEqual(['latest', 'after 1', 'latest', 'after 1', 'latest'])
    })

    it('reads again only once when the queued-state check waits as well', async () => {
        const id = sessionId('connect-during-first-page')
        const hub = startHub()
        hub.hold()
        void syncTailMessages(hub.api, id)

        hub.store()
        const connected = recoverWindowAfterSessionSseConnect(hub.api, id)
        const queuedState = syncTailMessages(hub.api, id, { ensureAfterCurrent: true })
        hub.push(id)
        hub.release()
        await Promise.all([connected, queuedState])

        expect(shownSeqs(id)).toEqual([1, 2, 3])
        expect(hub.asked).toEqual(['latest', 'after 1', 'latest'])
    })

    it.each(['first page', 'catch-up', 'latest page'])('finds a row behind more than a page of newer ones when the %s was running', async (running) => {
        const id = sessionId(`connect-before-a-burst-${running}`)
        const hub = startHub()
        if (running !== 'first page') await syncTailMessages(hub.api, id)
        hub.hold()
        void recoverWindowAfterGapResume(hub.api, id)
        if (running === 'latest page') await hub.answerCatchUp()

        hub.store()
        const connected = recoverWindowAfterSessionSseConnect(hub.api, id)
        hub.push(id, 250)
        hub.release()
        await connected

        expect(shownSeqs(id)).toEqual(seqs(1, 252))
    })

    it('ends although more than a page of rows arrives with each request', async () => {
        const { id, hub } = await openChat('bursts-during-recovery')
        hub.pushWithEachRequest(id, 250)

        await recoverWindowAfterGapResume(hub.api, id)

        expect(hub.asked).toEqual(['latest', 'after 1', 'after 201', 'latest', 'before 552', 'before 352'])
        expect(shownSeqs(id)).toEqual(seqs(852, 1251))
    })

    it('has the whole history when the pages in between reach its start', async () => {
        const { id, hub } = await openChat('rewrite-and-burst-during-recovery')
        hub.hold()
        const recovery = recoverWindowAfterGapResume(hub.api, id)
        hub.startNewEpoch()
        hub.push(id, 250)
        hub.release()
        await recovery

        expect(hub.asked).toEqual(['latest', 'after 1', 'latest', 'before 52'])
        expect(shownSeqs(id)).toEqual(seqs(1, 251))
        expect(getMessageWindowState(id).hasMore).toBe(false)
    })

    it('stops reading the pages in between when the chat is closed', async () => {
        const { id, hub } = await openChat('closed-during-recovery')
        hub.hold()
        const recovery = recoverWindowAfterGapResume(hub.api, id)
        hub.push(id, 450)
        await hub.answerCatchUp()
        await hub.answerLatest()
        clearMessageWindow(id)
        hub.release()
        await recovery

        expect(hub.asked).toEqual(['latest', 'after 1', 'latest', 'before 252'])
    })

    it('does not bring back a prompt that was cancelled before the pages in between were read', async () => {
        const { id, hub } = await openChat('cancelled-during-recovery')
        hub.hold()
        const recovery = recoverWindowAfterGapResume(hub.api, id)
        hub.push(id, 250)
        hub.push(id, 1, { localId: 'prompt', invokedAt: null })
        await hub.answerCatchUp()
        hub.cancelNewest(id)
        await hub.answerLatest()
        hub.release()
        await recovery

        expect(hub.asked).toEqual(['latest', 'after 1', 'latest', 'before 53', 'latest'])
        expect(shownSeqs(id)).toEqual(seqs(52, 251))
    })

    it.each(['loaded', 'new'])('does not bring back a %s prompt that is cancelled while the pages in between are on their way', async (prompt) => {
        const { id, hub } = await openChat(`cancelled-before-the-last-page-${prompt}`)
        hub.hold()
        const recovery = recoverWindowAfterGapResume(hub.api, id)
        hub.push(id, 250)
        if (prompt === 'loaded') hub.push(id, 1, { localId: 'prompt', invokedAt: null })
        else hub.store(1, { localId: 'prompt', invokedAt: null })
        await hub.answerCatchUp()
        await hub.answerLatest()
        hub.cancelNewest(id)
        hub.release()
        await recovery

        expect(hub.asked).toEqual(['latest', 'after 1', 'latest', 'before 53'])
        expect(shownSeqs(id)).toEqual(seqs(1, 251))
    })

    it.each(['first page', 'catch-up', 'reset'])('does not bring back a prompt that is cancelled while the %s is on its way', async (running) => {
        const id = sessionId(`cancelled-before-the-${running}`)
        const hub = startHub()
        if (running !== 'first page') await syncTailMessages(hub.api, id)
        if (running === 'reset') hub.startNewEpoch()
        hub.store(1, { localId: 'prompt', invokedAt: null })
        hub.hold()
        const sync = syncTailMessages(hub.api, id)
        hub.cancelNewest(id, 'localId')
        hub.release()
        await sync

        expect(shownSeqs(id)).toEqual([1])
    })

    it('does not bring back a cancelled prompt with the older page that completes the first one', async () => {
        const id = sessionId('cancelled-before-the-older-page')
        const hub = startHub()
        hub.store(1, { localId: 'prompt', invokedAt: null })
        hub.store(INITIAL_PAGE_SIZE, { content: makeToolMessages(1, 1)[0]!.content })
        hub.hold()
        const sync = syncTailMessages(hub.api, id)
        await hub.answerLatest()
        removeCancelledMessage(id, 'r2')
        hub.release()
        await sync

        expect(hub.asked).toEqual(['latest', 'before 3'])
        expect(shownSeqs(id)).toEqual([1, ...seqs(3, INITIAL_PAGE_SIZE + 2)])
    })

    it('keeps the history when a message was stored late before the pages in between were read', async () => {
        const { id, hub } = await openChat('late-row-during-recovery')
        hub.hold()
        const recovery = recoverWindowAfterGapResume(hub.api, id)
        hub.push(id, 250)
        await hub.answerCatchUp()
        hub.storeLate()
        await hub.answerLatest()
        hub.release()
        await recovery

        expect(hub.asked).toEqual(['latest', 'after 1', 'latest', 'before 52'])
        expect(shownSeqs(id)).toEqual(seqs(1, 251))
    })

    it('gives up when a page in between leads no further back', async () => {
        const id = sessionId('stuck-page-during-recovery')
        const page = (from: number) => latestResponse(Array.from({ length: 200 }, (_, index) => row(from + index)), {
            hasMore: true,
            nextBeforeAt: from * 100,
            nextBeforeSeq: from
        })
        const getMessages = vi.fn()
            .mockResolvedValueOnce(page(1))
            .mockResolvedValueOnce(afterResponse([], { nextAfterAt: 20_000, nextAfterSeq: 200, snapshotHeadAt: 20_000, snapshotHeadSeq: 200 }))
            .mockResolvedValue(page(301))
        const api = createApi(getMessages)
        await syncTailMessages(api, id)

        await recoverWindowAfterGapResume(api, id)

        expect(getMessages).toHaveBeenCalledTimes(4)
        expect(getMessageWindowState(id).warning).toBe('Message tail cursor did not advance')
    })

    it('keeps a row as the stream changed it while the catch-up was on its way', async () => {
        const { id, hub } = await openChat('change-during-catch-up')
        const [call, result] = makeToolMessages(2, 1)
        hub.store(100, { content: call!.content })
        hub.hold()
        const recovery = recoverWindowAfterGapResume(hub.api, id)
        hub.pushChange(id, 2, { content: result!.content })
        hub.push(id, 150)
        hub.release()
        await recovery

        // The latest page starts behind the row, so it can't correct it.
        expect(hub.asked).toEqual(['latest', 'after 1', 'latest'])
        expect(shownSeqs(id)).toEqual(seqs(1, 251))
        expect(getMessageWindowState(id).messages[1]?.content).toEqual(result!.content)
    })

    it('finds the first message of a chat behind more than a page of newer ones', async () => {
        const id = sessionId('connect-before-the-first-message')
        const hub = startHub(0)
        hub.hold()
        void syncTailMessages(hub.api, id)

        hub.store()
        const connected = recoverWindowAfterSessionSseConnect(hub.api, id)
        hub.push(id, 250)
        hub.release()
        await connected

        expect(shownSeqs(id)).toEqual(seqs(1, 251))
    })

    it('does not read on when the latest page holds the whole history', async () => {
        const id = sessionId('first-message-during-recovery')
        const hub = startHub(0)
        hub.hold()
        void syncTailMessages(hub.api, id)
        const connected = recoverWindowAfterSessionSseConnect(hub.api, id)
        await hub.answerFirstPage()
        hub.push(id)
        hub.release()
        await connected

        expect(hub.asked).toEqual(['latest', 'after 1', 'latest'])
        expect(shownSeqs(id)).toEqual([1])
    })

    it('finds the first message after everything was deleted', async () => {
        const { id, hub } = await openChat('connect-after-everything-was-deleted')
        hub.deleteAll()
        hub.hold()
        void recoverWindowAfterGapResume(hub.api, id)

        hub.store()
        const connected = recoverWindowAfterSessionSseConnect(hub.api, id)
        hub.push(id, 250)
        hub.release()
        await connected

        expect(shownSeqs(id)).toEqual(seqs(1, 251))
    })

    it('reads again when the first page has only tool calls and an older page completes it', async () => {
        const id = sessionId('connect-during-tool-only-page')
        const hub = startHub()
        hub.store(INITIAL_PAGE_SIZE, { content: makeToolMessages(1, 1)[0]!.content })
        hub.hold()
        void syncTailMessages(hub.api, id)

        hub.store()
        const connected = recoverWindowAfterSessionSseConnect(hub.api, id)
        hub.push(id)
        hub.release()
        await connected

        expect(shownSeqs(id)).toEqual(seqs(1, INITIAL_PAGE_SIZE + 3))
        expect(hub.asked).toEqual(['latest', 'before 2', `after ${INITIAL_PAGE_SIZE + 1}`, 'latest'])
    })

    it('reads again from the end of the new page when the catch-up was reset', async () => {
        const { id, hub } = await openChat('connect-during-reset')
        hub.startNewEpoch()
        hub.store(299)
        hub.hold()
        void recoverWindowAfterGapResume(hub.api, id)

        hub.store()
        const connected = recoverWindowAfterSessionSseConnect(hub.api, id)
        hub.push(id)
        hub.release()
        await connected

        expect(shownSeqs(id)).toEqual(seqs(101, 302))
        expect(hub.asked).toEqual(['latest', 'after 1', 'after 300', 'latest'])
    })

    it('keeps the oldest row of somebody who reads the history', async () => {
        const { id, hub } = await openChat('connect-while-reading-history')
        setMessageViewMode(id, 'history')
        hub.push(id, VISIBLE_WINDOW_SIZE - 1)
        hub.hold()
        void recoverWindowAfterGapResume(hub.api, id)
        // Only the latest page has this row, only the second read the next one.
        hub.store()
        await hub.answerCatchUp()

        hub.store()
        const connected = recoverWindowAfterSessionSseConnect(hub.api, id)
        hub.push(id)
        hub.release()
        await connected

        expect(shownSeqs(id)).toEqual(seqs(1, VISIBLE_WINDOW_SIZE + 3))
    })

    it('leaves a history window alone when the running recovery did not fit', async () => {
        const { id, hub } = await openChat('connect-during-overflow')
        setMessageViewMode(id, 'history')
        hub.push(id, HISTORY_WINDOW_SIZE - 1)
        hub.store()

        void recoverWindowAfterGapResume(hub.api, id)
        await recoverWindowAfterSessionSseConnect(hub.api, id)

        expect(getMessageWindowState(id).requiresLatestReset).toBe(true)
        expect(shownSeqs(id)).toEqual(seqs(1, HISTORY_WINDOW_SIZE))
        expect(hub.asked).toEqual(['latest', `after ${HISTORY_WINDOW_SIZE}`, 'latest'])
    })

    it('reloads a window that did not fit once its reader is back at the end', async () => {
        const { id, hub } = await openChat('connect-during-overflow-at-the-end')
        setMessageViewMode(id, 'history')
        hub.push(id, HISTORY_WINDOW_SIZE - 1)
        hub.hold()
        void recoverWindowAfterGapResume(hub.api, id)

        const connected = recoverWindowAfterSessionSseConnect(hub.api, id)
        hub.push(id)
        expect(getMessageWindowState(id).requiresLatestReset).toBe(true)
        setMessageViewMode(id, 'tail')
        hub.release()
        await connected

        expect(getMessageWindowState(id).requiresLatestReset).toBe(false)
        expect(shownSeqs(id).at(-1)).toBe(HISTORY_WINDOW_SIZE + 1)
        expect(hub.asked.at(-1)).toBe('latest')
    })

    it('hands a queued prompt from the second read to the queued-state check', async () => {
        const { id, hub } = await openChat('connect-queued-prompt')
        hub.hold()
        void recoverWindowAfterGapResume(hub.api, id)
        await hub.answerCatchUp()

        hub.store(1, { localId: 'prompt', invokedAt: null })
        void recoverWindowAfterSessionSseConnect(hub.api, id)
        const toCheck = syncTailMessages(hub.api, id, { ensureAfterCurrent: true })
            .then(() => getQueuedReconcileCandidateLocalIds(id))
        hub.release()

        expect(await toCheck).toEqual(['prompt'])
    })

    it('shares one recovery with the global stream when both connect together', async () => {
        const { id, hub } = await openChat('connect-together')

        await Promise.all([
            recoverWindowAfterGapResume(hub.api, id),
            recoverWindowAfterSessionSseConnect(hub.api, id)
        ])

        expect(hub.asked).toEqual(['latest', 'after 1', 'latest'])
    })

    it('does not read again for the global stream, which adds no messages', async () => {
        const { id, hub } = await openChat('global-stream-connects-later')
        hub.hold()
        const recovery = recoverWindowAfterGapResume(hub.api, id)
        await hub.answerCatchUp()

        const globalConnected = recoverWindowAfterGapResume(hub.api, id)
        hub.release()
        await Promise.all([recovery, globalConnected])

        expect(hub.asked).toEqual(['latest', 'after 1', 'latest'])
    })

    it('does not read again when it replaced the running sync', async () => {
        const { id, hub } = await openChat('connect-replaces-sync')
        hub.startNewEpoch()

        void syncTailMessages(hub.api, id)
        await recoverWindowAfterSessionSseConnect(hub.api, id)

        expect(hub.asked).toEqual(['latest', 'after 1', 'after 1'])
    })

    it('tries only once more when the running recovery fails', async () => {
        const { id, hub } = await openChat('connect-while-offline')
        hub.setOffline(true)

        void recoverWindowAfterGapResume(hub.api, id)
        await recoverWindowAfterSessionSseConnect(hub.api, id)

        expect(hub.asked).toEqual(['latest', 'after 1', 'after 1'])
    })

    it('continues a failed recovery where its pages ended, not behind the live rows', async () => {
        const { id, hub } = await openChat('recovery-fails-halfway')
        hub.store(250)
        hub.hold()
        const recovery = recoverWindowAfterGapResume(hub.api, id)
        hub.setOffline(true)
        hub.release()
        await recovery
        hub.push(id, 250)

        hub.setOffline(false)
        await recoverWindowAfterGapResume(hub.api, id)

        expect(shownSeqs(id)).toEqual(seqs(502 - VISIBLE_WINDOW_SIZE, 501))
        expect(hub.asked).toEqual(['latest', 'after 1', 'after 201', 'after 201', 'after 401', 'latest'])
    })
})

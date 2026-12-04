/** Narrow gateway routing-conflict recovery, never a generic 400/stream retry. */
export function isResourceConflict(failure: any): boolean {
  const detail = `${failure?.message ?? ''} ${failure?.code ?? ''}`
  return /(?:该|此)?(?:话题|会话|对话).{0,40}(?:另一个|其他|其它).{0,20}上游资源/.test(detail)
    || /\b(?:topic|conversation|session)\b.{0,80}\b(?:created|belongs|bound)\b.{0,80}\b(?:another|different)\b.{0,30}\b(?:upstream|resource)\b/i.test(detail)
}

/** Only provider replay envelopes are discarded; message and tool identities remain intact. */
export function detachResourceRequest(options: any, stripReasoning: boolean): any {
  return {
    ...options,
    messages: options.messages.map((message: any) => {
      if (message.role !== 'assistant') return message
      const source = { ...message.source }
      delete source.replayState
      return {
        ...message,
        source,
        content: stripReasoning
          ? message.content.filter((block: any) => block.type !== 'reasoning')
          : message.content,
      }
    }),
  }
}

/** At most two additional dispatches. Any published nonterminal frame fences replay. */
export async function* recoverResourceStream(options: any, initial: () => AsyncIterable<any>, replay: (options: any) => AsyncIterable<any>) {
  let current = options
  let dispatch = initial
  let published = false
  for (let attempt = 0; ; attempt++) {
    let retry = false
    for await (const chunk of dispatch()) {
      const failure = chunk.type === 'finish' && chunk.reason?.kind === 'error' ? chunk.reason.failure : undefined
      if (failure && isResourceConflict(failure) && !published && attempt < 2 && !options.signal?.aborted) {
        current = detachResourceRequest(current, attempt === 1)
        retry = true
        break
      }
      // Conservative: even usage/block-start frames count as output; no buffering of partial turns.
      if (chunk.type !== 'finish') published = true
      // Do not hand an exhausted/unsafe conflict to generic request retry policies.
      yield failure && isResourceConflict(failure)
        ? { ...chunk, reason: { ...chunk.reason, failure: { ...failure, code: 'UPSTREAM_RESOURCE_CONFLICT', originalCode: failure.code } } }
        : chunk
    }
    if (!retry) return
    if (options.signal?.aborted) return
    dispatch = () => replay(current)
  }
}

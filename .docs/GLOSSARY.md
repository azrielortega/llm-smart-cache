# LLM Smart Cache

A semantic cache that answers a Question from a previously answered, similar Question instead of calling the LLM again.

## Language

### Contents

**Cache**:
The set of Entries built under one Model Binding, kept together in one directory.

**Question**:
The text a user asks, both as it arrives and as it is stored in an Entry.
_Avoid_: Query, prompt, user input

**Answer**:
The text served back for a Question, whether it came from an Entry or from the LLM.
_Avoid_: Response, reply, completion

**Entry**:
One Question the LLM actually answered, together with its Answer and when it was created and last hit. A paraphrase that hits never becomes its own Entry.
_Avoid_: Record, item

### Lookup

**Lookup**:
Checking the cache for an Entry close enough to a Question to reuse its Answer.
_Avoid_: Query (as a verb)

**Neighbor**:
An Entry among the nearest few to a Question, considered during a Lookup.

**Hit Threshold**:
The largest squared L2 distance between a Question and a Fresh Neighbor that still counts as a Hit.
_Avoid_: Max distance, similarity cutoff

**Hit**:
A Lookup that finds a Fresh Neighbor within the Hit Threshold and serves its Answer without calling the LLM.

**Miss**:
A Lookup that finds no such Neighbor, so the LLM is called and a new Entry is stored.

### Lifecycle

**Fresh**:
An Entry younger than the TTL, measured from when it was created, regardless of how often it is hit.

**Expired**:
An Entry older than the TTL; it can no longer produce a Hit.
_Avoid_: Stale (for Entries)

**Eviction**:
Removing the least recently hit Entries when the cache holds more than its maximum size.
_Avoid_: Expiry (that is age, not size)

**Model Binding**:
The fixed pair of embedding model and LLM a cache was built with; a cache is never used with a different pair.

### Measurement

**Hit Rate**:
The share of Lookups that are Hits.

**Labeled Pair**:
Two Questions marked as paraphrases or not, used to choose the Hit Threshold. Its labels are expected outcomes, not the result of a Lookup.

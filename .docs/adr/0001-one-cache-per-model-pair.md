# One cache per embedding model and LLM

A cache directory records the embedding model and LLM it was built with and refuses to load, when non-empty, under a different one. Vectors from different embedding models are not comparable, and Answers from a different LLM would be served as if current. We chose to fail loudly and require a fresh cache directory over re-embedding stored Questions or mixing models, because both alternatives silently degrade Hit quality and add migration code for a rare event.

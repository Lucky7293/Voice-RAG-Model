# Extracted text: Voice RAG Hackathon Execution Plan.pdf
- Source file: C:\Users\lucky\Downloads\Voice RAG Hackathon Execution Plan.pdf
- Pages: 14

## Page 1

Architecting an Ultra-Low Latency 
Voice-Enabled
 
Multilingual
 
RAG
 
Pipeline:
 
A
 
Technical
 
Blueprint
 Executive Summary 
The HH Goa 2026 Hackathon Task 2 presents a formidable engineering challenge: the 
construction
 
of
 
a
 
complete,
 
voice-enabled
 
Retrieval-Augmented
 
Generation
 
(RAG)
 
system
 
with
 
an
 
end-to-end
 
latency
 
budget
 
of
 
under
 
200
 
milliseconds.
 
Operating
 
against
 
the
 
comprehensive
 
ai4bharat/MSMARCO-XI
 
dataset,
 
the
 
pipeline
 
must
 
successfully
 
navigate
 
the
 
complex
 
transition
 
from
 
spoken
 
audio
 
in
 
diverse
 
Indic
 
languages
 
to
 
accurate,
 
contextually
 
grounded,
 
and
 
safely
 
guardrailed
 
text
 
generation.
 
Achieving
 
this
 
level
 
of
 
performance
 
requires
 
a
 
fundamental
 
departure
 
from
 
traditional
 
sequential
 
RAG
 
architectures,
 
which
 
typically
 
exhibit
 
multi-second
 
response
 
times.
 
Instead,
 
the
 
architecture
 
must
 
rely
 
on
 
aggressive
 
asynchronous
 
processing,
 
highly
 
optimized
 
hardware-accelerated
 
runtimes,
 
and
 
deep
 
pipeline
 
parallelism.
 This research report provides an exhaustive, expert-level architectural blueprint designed to 
fulfill
 
and
 
exceed
 
the
 
hackathon's
 
rigorous
 
technical
 
and
 
procedural
 
mandates.
 
The
 
analysis
 
delves
 
deeply
 
into
 
multi-strategy
 
chunking
 
topologies,
 
the
 
integration
 
of
 
ultra-low
 
latency
 
Speech-to-Text
 
(STT)
 
streaming
 
via
 
WebSockets,
 
the
 
deployment
 
of
 
Open
 
Neural
 
Network
 
Exchange
 
(ONNX)
 
runtimes
 
for
 
sub-15ms
 
embedding
 
generation,
 
memory-mapped
 
vector
 
search
 
execution,
 
and
 
type-safe
 
agent
 
orchestration
 
using
 
Pydantic
 
AI.
 
Furthermore,
 
it
 
details
 
the
 
programmatic
 
enforcement
 
of
 
safety
 
constraints
 
through
 
NeMo
 
Guardrails
 
and
 
evaluates
 
bleeding-edge
 
inference
 
engines
 
capable
 
of
 
meeting
 
the
 
stringent
 
Time-to-First-Token
 
(TTFT)
 
requirements.
 
By
 
adhering
 
to
 
the
 
principles
 
outlined
 
in
 
this
 
report,
 
development
 
teams
 
can
 
construct
 
a
 
highly
 
robust,
 
scalable
 
system
 
that
 
not
 
only
 
satisfies
 
the
 
200ms
 
latency
 
threshold
 
but
 
also
 
fulfills
 
all
 
deployment
 
and
 
submission
 
requirements
 
ahead
 
of
 
the
 
August
 
22,
 
2026
 
deadline.
 
Hackathon Project Constraints and Deployment 
Strategy
 
Before delving into the low-level systems architecture, it is critical to operationalize the specific 
constraints
 
and
 
deliverables
 
mandated
 
by
 
the
 
HH
 
Goa
 
2026
 
Hackathon
 
guidelines.
 
The
 
project
 
is
 
strictly
 
time-bound,
 
launching
 
on
 
August
 
13,
 
2026,
 
and
 
terminating
 
precisely
 
at
 
11:59
 
PM
 
on
 
August
 
22,
 
2026.
 
The
 
evaluation
 
criteria
 
extend
 
beyond
 
mere
 
functional
 
completion;
 
they
 
enforce
 
a
 
high
 
standard
 
of
 
deployment
 
readiness
 
and
 
public
 
visibility.
 The final submission requires a live working link of the deployed application, alongside a fully 
documented
 
GitHub
 
repository.
 
Because
 
resubmissions
 
are
 
strictly
 
prohibited,
 
the
 
deployment
 
pipeline
 
must
 
utilize
 
continuous
 
integration
 
and
 
continuous
 
deployment
 
(CI/CD)
 
practices
 
to
 
ensure
 
the
 
live
 
environment
 
reflects
 
the
 
finalized,
 
stable
 
build
 
prior
 
to
 
form
 
submission.
 
Furthermore,
 
the
 
deliverables
 
include
 
two
 
distinct
 
video
 
presentations:
 
a
 
90-second
 
process-oriented
 
video
 
detailing
 
the
 
team's
 
engineering
 
workflow,
 
and
 
a
 
separate
 
demonstration

## Page 2

video showcasing the end-to-end functionality of the live RAG application. Crucially, the hackathon mandates a strict promotional requirement. Every individual team 
member
 
must
 
upload
 
both
 
videos
 
to
 
Instagram,
 
X
 
(formerly
 
Twitter),
 
and
 
LinkedIn,
 
ensuring
 
at
 
least
 
one
 
Instagram
 
account
 
is
 
public,
 
and
 
every
 
post
 
must
 
be
 
tagged
 
with
 
#RAGInGoa.
 
Failure
 
to
 
execute
 
these
 
non-technical
 
deployment
 
and
 
promotional
 
steps
 
will
 
result
 
in
 
disqualification,
 
regardless
 
of
 
the
 
underlying
 
architectural
 
brilliance.
 
The 200ms Latency Budget and Asynchronous 
Parallelism
 
Achieving a sub-200ms end-to-end latency—measured from the user's final spoken utterance to 
the
 
final
 
output
 
generation—requires
 
strict
 
nanosecond-level
 
management
 
across
 
all
 
computational
 
stages.
 
In
 
standard
 
RAG
 
topologies,
 
systems
 
suffer
 
from
 
cascading
 
delays:
 
the
 
application
 
waits
 
for
 
the
 
STT
 
engine
 
to
 
finalize,
 
then
 
waits
 
for
 
the
 
embedding
 
model,
 
then
 
waits
 
for
 
the
 
vector
 
database,
 
and
 
finally
 
waits
 
for
 
the
 
Large
 
Language
 
Model
 
(LLM)
 
to
 
generate
 
a
 
response.
 
This
 
sequential
 
dependency
 
graph
 
easily
 
results
 
in
 
2
 
to
 
4
 
seconds
 
of
 
latency.
 To satisfy the 200ms boundary, the architecture must leverage predictive execution, aggressive 
buffering,
 
and
 
asynchronous
 
I/O.
 
The
 
latency
 
budget
 
must
 
be
 
theoretically
 
distributed
 
across
 
the
 
critical
 
path,
 
assuming
 
that
 
the
 
LLM's
 
TTFT
 
is
 
the
 
primary
 
bottleneck.
 Computational Stage Target Latency Allocation Architectural Mechanism and Optimization Strategy STT Final Commit 30ms – 50ms Sarvam saaras:v3 or ElevenLabs Scribe v2 Realtime via WebSockets; highly tuned Voice Activity Detection (VAD) for instant silence detection. Embedding Generation 10ms – 15ms FastEmbed executing multilingual-e5-small on ONNX Runtime (CPU/GPU) with thread-locking and INT8 quantization. Vector Retrieval 5ms – 10ms LanceDB utilizing memory-mapped, zero-copy reads, or a similarly optimized local Qdrant instance. Guardrail Evaluation 10ms – 20ms NeMo Guardrails executing highly quantized parallel heuristics or local ONNX classifiers. LLM Inference (TTFT) 100ms – 120ms Cerebras Inference (Llama 3.1 8B) leveraging Wafer-Scale Engines, or highly optimized Groq endpoints. Total End-to-End 155ms – 215ms Assumes asynchronous overlapping of Guardrails and Retrieval stages where

## Page 3

Computational Stage Target Latency Allocation Architectural Mechanism and Optimization Strategy possible. To operate within this margin, the system must utilize Python's asyncio framework 
comprehensively.
 
Synchronous
 
blocking
 
calls
 
to
 
any
 
external
 
API
 
or
 
database
 
will
 
immediately
 
destroy
 
the
 
latency
 
budget.
 
The
 
LLM
 
generation
 
speed
 
itself
 
(throughput)
 
must
 
exceed
 
600
 
tokens
 
per
 
second
 
to
 
ensure
 
that
 
the
 
final
 
output
 
is
 
delivered
 
within
 
the
 
target,
 
depending
 
on
 
the
 
requested
 
response
 
length.
 
Foundational Knowledge Base: 
ai4bharat/MSMARCO-XI
 
The core knowledge repository for this RAG implementation is the ai4bharat/MSMARCO-XI 
dataset,
 
a
 
cornerstone
 
of
 
the
 
IndicRAGSuite
 
developed
 
by
 
researchers
 
at
 
AI4Bharat.
 
The
 
original
 
MS
 
MARCO
 
dataset,
 
constructed
 
from
 
real-world
 
Bing
 
search
 
queries,
 
has
 
long
 
served
 
as
 
the
 
gold
 
standard
 
for
 
English
 
machine
 
reading
 
comprehension
 
and
 
passage
 
ranking.
 
However,
 
extending
 
these
 
capabilities
 
to
 
the
 
linguistic
 
diversity
 
of
 
India
 
required
 
massive
 
synthetic
 
translation
 
and
 
human
 
verification.
 The MSMARCO-XI dataset addresses this gap by providing high-quality translations across 13 
constitutionally
 
recognized
 
Indian
 
languages,
 
including
 
Assamese,
 
Bengali,
 
Gujarati,
 
Hindi,
 
Kannada,
 
Malayalam,
 
Marathi,
 
Nepali,
 
Odia,
 
Punjabi,
 
Sanskrit,
 
Tamil,
 
Telugu,
 
and
 
Urdu.
 
The
 
translation
 
process
 
utilized
 
the
 
advanced
 
Llama
 
3.3
 
70B
 
model,
 
preserving
 
the
 
full-paragraph
 
structure
 
of
 
the
 
English
 
source
 
material
 
rather
 
than
 
segmenting
 
it
 
into
 
isolated
 
sentences.
 
This
 
preservation
 
of
 
full-paragraph
 
coherence
 
is
 
critical
 
for
 
downstream
 
RAG
 
applications,
 
as
 
it
 
maintains
 
semantic
 
alignment
 
and
 
domain
 
fidelity
 
across
 
complex
 
agglutinative
 
languages
 
and
 
Subject-Object-Verb
 
(SOV)
 
grammatical
 
structures.
 
Dataset Schema and Structural Extraction 
The dataset is hosted on Hugging Face and distributed in optimized Parquet and JSONL 
formats,
 
scaling
 
between
 
10
 
million
 
and
 
100
 
million
 
rows.
 
Accessing
 
the
 
dataset
 
programmatically
 
via
 
the
 
Hugging
 
Face
 
datasets
 
library
 
reveals
 
a
 
highly
 
nested
 
dictionary
 
structure
 
for
 
each
 
record,
 
designed
 
to
 
retain
 
both
 
the
 
original
 
context
 
and
 
translation
 
metadata.
 When parsed, each record contains the following critical fields: ● query : The translated search query in the target Indic script, representing the user's 
intent.
 ● Answer : The translated ground-truth answer, ideal for evaluating generative accuracy. ● passages : A complex dictionary containing the retrieval corpus: ○ Translated_passages: A list of passage texts translated into the target language. ○ English_passages: The original English text corresponding to the translations. ○ is_selected: A binary array (1 or 0) indicating which specific passage contains the 
factual
 
basis
 
for
 
the
 
query's
 
answer.
 ● meta : Extensive translation telemetry, including model_name, temperature, max_tokens, 
and
 
various
 
sampling
 
penalties
 
applied
 
during
 
the
 
synthetic
 
generation
 
phase.
 The dual availability of English_passages and Translated_passages provides a distinct 
architectural
 
advantage.
 
Multilingual
 
embedding
 
models
 
often
 
exhibit
 
higher
 
dimensional

## Page 4

stability and semantic density when operating on English text due to the disproportionate 
volume
 
of
 
English
 
data
 
in
 
their
 
pre-training
 
corpora.
 
Consequently,
 
the
 
system
 
architecture
 
can
 
employ
 
a
 
cross-lingual
 
retrieval
 
strategy:
 
generating
 
embeddings
 
from
 
the
 
English_passages
 
for
 
highly
 
accurate
 
vector
 
similarity
 
searches,
 
while
 
returning
 
the
 
corresponding
 
Translated_passages
 
to
 
the
 
LLM
 
to
 
ground
 
the
 
final
 
response
 
in
 
the
 
user's
 
native
 
language.
 
Advanced Multi-Strategy Chunking Topologies 
The hackathon guidelines explicitly penalize simplistic, fixed-size chunking approaches, 
demanding
 
a
 
"vast"
 
and
 
sophisticated
 
chunking
 
strategy
 
that
 
demonstrates
 
deep
 
conceptual
 
thought
 
regarding
 
data
 
segmentation,
 
indexing,
 
and
 
retrieval.
 
Natural
 
language
 
syntax
 
varies
 
wildly
 
across
 
the
 
13
 
Indic
 
scripts
 
supported
 
by
 
MSMARCO-XI.
 
Breaking
 
a
 
Hindi
 
or
 
Malayalam
 
sentence
 
at
 
an
 
arbitrary
 
character
 
count
 
can
 
sever
 
critical
 
contextual
 
dependencies,
 
rendering
 
the
 
resulting
 
chunk
 
semantically
 
meaningless
 
to
 
an
 
embedding
 
model.
 To satisfy the requirement for multiple chunking strategies, overlap handling, and semantic 
splitting,
 
the
 
architecture
 
must
 
implement
 
a
 
multi-layered
 
text
 
processing
 
pipeline.
 
Semantic Boundary and Morphological Chunking 
Semantic chunking respects the natural morphological boundaries of the text. Rather than 
splitting
 
by
 
an
 
arbitrary
 
character
 
limit
 
(e.g.,
 
512
 
characters),
 
the
 
system
 
utilizes
 
language-specific
 
Natural
 
Language
 
Processing
 
(NLP)
 
tokenizers
 
to
 
identify
 
sentence
 
terminations
 
and
 
logical
 
breakpoints.
 To maintain context across adjacent chunks, a sliding window with deterministic semantic 
overlap
 
must
 
be
 
utilized.
 
If
 
C_i
 
represents
 
the
 
i-th
 
chunk,
 
the
 
overlap
 
ratio
 
R
 
ensures
 
that
 
entities
 
spanning
 
the
 
boundary
 
of
 
two
 
sentences
 
are
 
preserved:
 R = \frac{\vert{}C_i \cap C_{i-1}\vert{}}{\vert{}C_i\vert{}} An overlap ratio of 15% to 20% is generally optimal for semantic preservation. When 
encountering
 
exceptionally
 
long,
 
run-on
 
sentences
 
that
 
exceed
 
the
 
embedding
 
model's
 
maximum
 
sequence
 
length,
 
a
 
fallback
 
recursive
 
character
 
splitter
 
must
 
be
 
engaged.
 
This
 
fallback
 
mechanism
 
should
 
prioritize
 
breaking
 
on
 
punctuation
 
marks
 
common
 
in
 
Indic
 
scripts,
 
such
 
as
 
the
 
Danda
 
(
।
)
 
in
 
Devanagari,
 
before
 
resorting
 
to
 
whitespace
 
or
 
character-level
 
splits.
 
Metadata-Aware Contextual Injection 
To maximize the efficacy of vector search, isolating text chunks is insufficient. Relevant 
metadata
 
must
 
be
 
concatenated
 
directly
 
into
 
the
 
chunk's
 
text
 
space
 
prior
 
to
 
embedding
 
generation—a
 
technique
 
categorized
 
as
 
metadata-aware
 
chunking.
 
For
 
the
 
MSMARCO-XI
 
dataset,
 
the
 
chunk
 
schema
 
should
 
be
 
programmatically
 
transformed
 
into
 
a
 
dense,
 
descriptive
 
string.
 For example, a chunk derived from a translated passage should be formatted as: "Language: 
[target_lang]
 
|
 
Query
 
Type:
 
[query_type]
 
|
 
Content:
 
[Translated_passage]"
 This explicit localization grounds the embedding model, forcing it to map the vector into a highly 
specific
 
linguistic
 
region
 
of
 
its
 
latent
 
space.
 
This
 
is
 
particularly
 
vital
 
when
 
utilizing
 
multilingual
 
encoders
 
that
 
might
 
otherwise
 
conflate
 
closely
 
related
 
scripts
 
(such
 
as
 
Hindi
 
and
 
Marathi,
 
both
 
of
 
which
 
utilize
 
the
 
Devanagari
 
script).
 
Furthermore,
 
the
 
is_selected
 
flag
 
from
 
the
 
raw
 
dataset
 
must
 
be
 
preserved
 
as
 
a
 
payload
 
attribute
 
in
 
the
 
vector
 
database.
 
This
 
allows
 
the
 
retrieval
 
engine

## Page 5

to prioritize passages known to contain ground-truth factual answers when ranking similarity 
scores.
 
Parent-Child Auto-Merging Architecture 
To resolve the inherent tension in RAG systems—where dense retrieval models perform best on 
small,
 
highly
 
specific
 
chunks
 
(128-256
 
tokens),
 
while
 
Large
 
Language
 
Models
 
generate
 
superior
 
responses
 
when
 
provided
 
with
 
broad,
 
comprehensive
 
context—the
 
system
 
must
 
implement
 
a
 
Parent-Child
 
chunking
 
architecture.
 1. Ingestion: The complete, unsegmented passage is stored in a document database or 
payload
 
store
 
as
 
a
 
"Parent"
 
document.
 2. Segmentation: The Parent document is subdivided into multiple, overlapping "Child" 
chunks
 
using
 
the
 
semantic
 
boundary
 
logic
 
described
 
above.
 3. Embedding: Only the small Child chunks are embedded and inserted into the vector 
database.
 
Each
 
Child
 
chunk
 
retains
 
a
 
deterministic
 
metadata
 
reference
 
(e.g.,
 
parent_document_id)
 
to
 
its
 
origin.
 4. Retrieval and Merging: During a query, the vector database retrieves the top-K most 
similar
 
Child
 
chunks.
 
The
 
system
 
then
 
inspects
 
the
 
parent_document_id
 
of
 
these
 
results.
 
If
 
multiple
 
retrieved
 
Child
 
chunks
 
belong
 
to
 
the
 
same
 
Parent
 
document,
 
the
 
system
 
discards
 
the
 
fragmented
 
children
 
and
 
fetches
 
the
 
full
 
Parent
 
document
 
from
 
the
 
store.
 5. Generation: The unified Parent document is injected into the LLM prompt, providing 
massive
 
context
 
for
 
generation
 
while
 
ensuring
 
the
 
retrieval
 
was
 
highly
 
precise.
 This multi-faceted approach directly satisfies the hackathon's requirement for a robust, 
thoughtful
 
indexing
 
strategy.
 
High-Velocity Embedding Generation and Vector 
Search
 
Processing text embeddings and executing vector similarity searches within a tight latency 
envelope
 
prohibits
 
the
 
use
 
of
 
network-bound
 
proprietary
 
embedding
 
APIs
 
(such
 
as
 
OpenAI's
 
endpoints).
 
Network
 
round-trips
 
introduce
 
unacceptable
 
jitter
 
and
 
latency
 
spikes.
 
Therefore,
 
embeddings
 
must
 
be
 
generated
 
entirely
 
locally,
 
utilizing
 
hardware-accelerated
 
runtimes.
 
Open Neural Network Exchange (ONNX) and FastEmbed 
The fastembed Python library, executed atop the ONNX Runtime, provides the optimal 
infrastructure
 
for
 
achieving
 
sub-15ms
 
embedding
 
generation.
 
Unlike
 
traditional
 
PyTorch
 
inference
 
pipelines,
 
which
 
suffer
 
from
 
Python's
 
Global
 
Interpreter
 
Lock
 
(GIL)
 
and
 
dynamic
 
computational
 
graph
 
overhead,
 
the
 
ONNX
 
Runtime
 
operates
 
as
 
a
 
highly
 
optimized
 
C++
 
engine.
 By utilizing models quantized to INT8 (8-bit integer) precision, FastEmbed dramatically reduces 
memory
 
bandwidth
 
requirements,
 
enabling
 
massive
 
speedups
 
on
 
both
 
CPU
 
and
 
GPU
 
hardware
 
without
 
sacrificing
 
significant
 
retrieval
 
accuracy.
 
The
 
removal
 
of
 
dynamic
 
tensor
 
allocations
 
and
 
Python
 
loops
 
results
 
in
 
a
 
highly
 
deterministic
 
latency
 
profile.
 For multilingual support encompassing the diverse scripts of MSMARCO-XI, two specific 
embedding
 
models
 
are
 
recommended:
 1. intfloat/multilingual-e5-small : This model features a compact 12-layer architecture and 
a
 
384-dimensional
 
embedding
 
space.
 
Initialized
 
from

## Page 6

microsoft/Multilingual-MiniLM-L12-H384, it supports 100 languages. Its smaller 
dimensionality
 
linearly
 
reduces
 
the
 
computational
 
cost
 
of
 
cosine
 
similarity
 
calculations
 
during
 
the
 
vector
 
search
 
phase.
 2. BAAI/bge-m3 : A heavier, state-of-the-art multilingual model containing 567 million 
parameters.
 
While
 
it
 
offers
 
superior
 
accuracy,
 
deploying
 
it
 
within
 
the
 
200ms
 
latency
 
budget
 
necessitates
 
GPU
 
acceleration
 
(e.g.,
 
CUDAExecutionProvide[span_48](start_span)[span_48](end_span)[span_49](start_span)[
span_49](end_span)r)
 
via
 
the
 
ONNX
 
Runtime.
 To extract maximum performance from the ONNX execution provider, aggressive thread 
management
 
is
 
mandatory.
 
Default
 
configurations
 
often
 
oversubscribe
 
CPU
 
threads,
 
leading
 
to
 
thread
 
thrashing
 
and
 
context-switching
 
delays
 
that
 
destroy
 
P99
 
latency
 
metrics.
 
The
 
execution
 
provider
 
must
 
be
 
explicitly
 
constrained:
 import onnxruntime as ort 
 
#
 
Optimizing
 
the
 
Execution
 
Provider
 
fo[span_52](start_span)[span_52](end_span)r
 
strict
 
latency
 
control
 
providers
 
=
 
[
 
 
("CUDAExecutionProvider",
 
{"cudnn_conv_algo_search":
 
"DEFAULT"}),
 
 
("CPUExecutionProvider",
 
{"intra_op_num_threads":
 
4})
 
 
]
 
session
 
=
 
ort.InferenceSession("model.int8.onnx",
 
providers=providers)
 
 By explicitly setting intra_op_num_threads and forcing dynamic graph fusions, the architecture 
guarantees
 
minimal
 
overhead
 
during
 
the
 
embedding
 
phase.
 
Memory-Mapped Vector Retrieval via LanceDB 
While robust vector databases like Qdrant, Milvus, and pgvector are industry standards, 
satisfying
 
single-digit
 
millisecond
 
latency
 
requires
 
eliminating
 
memory
 
deserialization
 
bottlenecks.
 
LanceDB
 
provides
 
an
 
unparalleled
 
advantage
 
in
 
this
 
domain
 
through
 
its
 
use
 
of
 
the
 
Lance
 
columnar
 
data
 
format.
 Because LanceDB heavily utilizes memory-mapped files, vector queries can execute directly 
against
 
data
 
residing
 
on
 
disk
 
or
 
in
 
the
 
OS
 
page
 
cache
 
without
 
requiring
 
the
 
database
 
to
 
load
 
the
 
entire
 
index
 
into
 
RAM.
 
This
 
zero-copy
 
read
 
capability
 
allows
 
LanceDB's
 
Python
 
API
 
to
 
execute
 
similarity
 
searches
 
in
 
under
 
5
 
milliseconds.
 
Upon
 
retrieving
 
the
 
top-K
 
vectors,
 
LanceDB
 
swiftly
 
extracts
 
the
 
associated
 
metadata
 
payloads,
 
seamlessly
 
facilitating
 
the
 
Parent-Child
 
chunk
 
replacement
 
logic
 
before
 
passing
 
the
 
finalized
 
context
 
window
 
to
 
the
 
language
 
model.
 
Streaming Speech-to-Text (STT) Architectural 
Topologies
 
Processing voice input with ultra-low latency fundamentally requires a WebSocket-based 
streaming
 
architecture.
 
Waiting
 
for
 
a
 
user
 
to
 
finish
 
speaking,
 
saving
 
the
 
audio
 
file,
 
uploading
 
it
 
via
 
a
 
REST
 
API,
 
and
 
awaiting
 
a
 
JSON
 
response
 
guarantees
 
failure
 
against
 
the
 
200ms
 
benchmark.
 
The
 
system
 
must
 
process
 
raw
 
audio
 
chunks
 
on
 
the
 
fly.
 
The
 
hackathon
 
explicitly
 
restricts
 
the
 
choice
 
of
 
STT
 
providers
 
to
 
either
 
Sarvam
 
AI
 
or
 
ElevenLabs.

## Page 7

Sarvam AI: The saaras:v3 Streaming Protocol 
Sarvam AI's models are explicitly engineered for the linguistic complexities of the Indian 
subcontinent,
 
natively
 
handling
 
mid-sentence
 
code-mixing
 
(e.g.,
 
fluidly
 
switching
 
between
 
Hindi
 
and
 
English
 
syntax)
 
across
 
22
 
Indian
 
languages.
 
The
 
streaming
 
API
 
utilizes
 
WebSockets
 
(wss://api.sarvam.ai/speech-to-text/ws)
 
and
 
offers
 
extensive
 
parameterization
 
for
 
Voice
 
Activity
 
Detection
 
(VAD).
 To minimize latency with Sarvam AI, several critical WebSocket parameters must be 
aggressively
 
tuned:
 ● mode="transcribe": Ensures the output is formatted in the native script, avoiding the 
overhead
 
of
 
simultaneous
 
translation.
 ● high_vad_sensitivity=True: Configures the server-side VAD to detect the cessation of 
human
 
speech
 
instantaneously,
 
preventing
 
the
 
model
 
from
 
waiting
 
for
 
trailing
 
background
 
noise.
 ● flush_signal=True: A vital feature allowing the client application to manually force the 
termination
 
of
 
the
 
audio
 
buffer.
 
If
 
the
 
client-side
 
browser
 
detects
 
silence,
 
it
 
can
 
emit
 
a
 
flush
 
signal,
 
forcing
 
Sarvam
 
to
 
finalize
 
the
 
transcription
 
immediately.
 The implementation relies heavily on asynchronous base64 encoding and WebSocket frame 
management
 
to
 
prevent
 
blocking
 
the
 
main
 
Python
 
event
 
loop:
 # Utilizing Sarvam's Async SDK for 
no[span_65](start_span)[span_65](end_span)n-blocking
 
STT
 
streaming
 
import
 
asyncio
 
import
 
base64
 
from
 
sarvamai
 
import
 
AsyncSarvamAI
 
 
async
 
def
 
instant_processing(audio_stream):
 
 
client
 
=
 
AsyncSarvamAI(api_subscription_key="YOUR_SARVAM_KEY")
 
 
 
 
async
 
with
 
client.speech_to_text_streaming.connect(
 
 
model="saaras:v3",
 
 
mode="transcribe",
 
 
language_code="hi-IN",
 
 
high_vad_sensitivity=True,
 
 
flush_signal=True
 
 
)
 
as
 
ws:
 
 
#
 
Stream
 
raw
 
PCM
 
or
 
WAV
 
chunks
 
asynchronously
 
 
await
 
ws.transcribe(audio=audio_stream,
 
encoding="audio/wav",
 
sample_rate=16000)
 
 
 
 
#
 
Force
 
immediate
 
processing
 
to
 
mini[span_66](start_span)[span_66](end_span)mize
 
Time-to-First-Token
 
 
await
 
ws.flush()
 
 
 
 
 
async
 
for
 
message
 
in
 
ws:
 
 
return
 
message
 
#
 
Pass
 
transcript
 
directly
 
to
 
the
 
RAG
 
pipeline

## Page 8

ElevenLabs: Scribe v2 Realtime and Commit Strategies 
Alternatively, ElevenLabs' Scribe v2 Realtime model is an ultra-low latency powerhouse, 
achieving
 
transcriptions
 
in
 
approximately
 
150
 
milliseconds
 
across
 
over
 
90
 
languages.
 
The
 
Scribe
 
v2
 
architecture
 
achieves
 
this
 
velocity
 
through
 
predictive
 
transcription,
 
anticipating
 
probable
 
next
 
words
 
and
 
punctuation
 
to
 
eliminate
 
processing
 
lag.
 When architecting an integration with ElevenLabs, the central design decision is the 
management
 
of
 
the
 
Commit
 
Strategy.
 
The
 
API
 
emits
 
two
 
distinct
 
types
 
of
 
data
 
streams
 
over
 
the
 
WebSocket:
 1. Partial Transcripts : A real-time, live stream of words generated as the user speaks. 
Because
 
the
 
model
 
lacks
 
the
 
full
 
context
 
of
 
the
 
sentence,
 
these
 
partial
 
transcripts
 
are
 
subject
 
to
 
real-time
 
revision
 
(e.g.,
 
initially
 
transcribing
 
"I
 
scream"
 
before
 
revising
 
it
 
to
 
"Ice
 
cream"
 
as
 
the
 
context
 
clarifies).
 2. Committed Transcripts : Finalized segments that the engine guarantees will not change, 
typically
 
emitted
 
after
 
the
 
server
 
detects
 
a
 
silence
 
threshold.
 Relying solely on an automatic commit strategy wastes precious latency, as the server's silence 
detection
 
timeout
 
adds
 
hundreds
 
of
 
milliseconds
 
of
 
delay.
 
Conversely,
 
feeding
 
a
 
fluctuating
 
partial
 
transcript
 
into
 
the
 
vector
 
database
 
could
 
trigger
 
highly
 
inaccurate
 
RAG
 
retrievals
 
based
 
on
 
hallucinated
 
STT
 
text.
 The optimal hybrid approach requires the client application to monitor the partial transcript 
buffer.
 
Simultaneously,
 
a
 
highly
 
sensitive
 
local
 
WebRTC
 
VAD
 
instance
 
runs
 
in
 
the
 
browser
 
or
 
edge
 
node.
 
The
 
precise
 
millisecond
 
the
 
local
 
VAD
 
detects
 
the
 
end
 
of
 
the
 
user's
 
utterance,
 
the
 
client
 
issues
 
a
 
manual
 
commit
 
command
 
to
 
the
 
Scribe
 
v2
 
WebSocket,
 
instantly
 
freezing
 
the
 
partial
 
transcript
 
and
 
immediately
 
dispatching
 
it
 
to
 
the
 
downstream
 
embedding
 
and
 
retrieval
 
pipeline.
 
Agent Orchestration: The Pydantic AI Harness 
The hackathon specifications strictly forbid simple, raw prompt-in, text-out API calls. The 
Language
 
Model
 
must
 
be
 
governed
 
by
 
a
 
proper
 
harness
 
that
 
orchestrates
 
tool
 
calls,
 
enforces
 
structured
 
input/output
 
handling,
 
implements
 
retries,
 
and
 
manages
 
error
 
recovery
 
gracefully.
 The Pydantic AI framework is explicitly designed to fulfill these requirements. Built by the 
creators
 
of
 
Pydantic,
 
the
 
framework
 
brings
 
FastAPI-style
 
type
 
safety
 
to
 
AI
 
agents,
 
ensuring
 
that
 
LLM
 
outputs
 
conform
 
to
 
strictly
 
validated
 
Python
 
objects
 
rather
 
than
 
relying
 
on
 
brittle
 
string
 
parsing.
 
Dependency Injection and Asynchronous Tool Calling 
Pydantic AI operates using a dependency injection pattern (AgentDeps), which allows 
developers
 
to
 
securely
 
pass
 
the
 
LanceDB
 
connection
 
pool,
 
FastEmbed
 
session,
 
and
 
current
 
user
 
context
 
directly
 
into
 
the
 
agent's
 
execution
 
environment
 
without
 
relying
 
on
 
unstable
 
global
 
variables.
 The vector search mechanism is encapsulated as an asynchronous tool using the @agent.tool 
decorator.
 
When
 
the
 
STT
 
transcript
 
is
 
passed
 
to
 
the
 
AgentRunContext,
 
the
 
LLM
 
evaluates
 
the
 
user's
 
query
 
and
 
autonomously
 
executes
 
the
 
retrieval
 
tool.
 
Because
 
Pydantic
 
AI
 
automatically
 
translates
 
the
 
Python
 
function
 
signatures
 
into
 
strict
 
JSON
 
schemas
 
for
 
the
 
model,
 
the
 
LLM
 
reliably
 
invokes
 
the
 
vector
 
search
 
using
 
semantically
 
optimized
 
keywords
 
extracted
 
from
 
the

## Page 9

transcript, rather than naively querying the raw, conversational utterance. 
Fault Tolerance via Tenacity Event Loops 
Network requests to cloud-based LLM endpoints and localized database queries are inherently 
subject
 
to
 
transient
 
failures,
 
network
 
jitter,
 
and
 
rate
 
limiting.
 
A
 
production-grade
 
harness
 
must
 
anticipate
 
and
 
recover
 
from
 
these
 
faults
 
instantly.
 
Pydantic
 
AI
 
features
 
deep,
 
native
 
integration
 
with
 
the
 
Tenacity
 
library,
 
providing
 
asynchronous
 
retry
 
capabilities
 
via
 
the
 
Async[span_79](start_span)[span_79](end_span)[span_81](start_span)[span_81](end_span)Te
nacityTransport
 
layer.
 If the LLM generates a malformed tool call, or if the retrieval tool yields zero results, the 
framework
 
intercepts
 
the
 
resulting
 
ValidationError
 
or
 
ModelAPIError
 
and
 
triggers
 
a
 
localized
 
retry
 
loop.
 
To
 
preserve
 
the
 
overarching
 
200ms
 
latency
 
budget,
 
the
 
retry
 
configuration
 
must
 
be
 
highly
 
constrained:
 from tenacity import stop_after_attempt, wait_exponential 
from
 
pydantic_ai
 
import
 
Agent
 
 
#
 
Configuring
 
highly
 
aggressive
 
Tenacity
 
re[span_85](start_span)[span_85](end_span)tries
 
for
 
fault
 
recovery
 
retry_config
 
=
 
dict(
 
 
stop=stop_after_attempt(2),
 
 
 
wait=wait_exponential(multiplier=0.05,
 
min=0.01,
 
max=0.05)
 
)
 
#
 
This
 
prevents
 
infinite
 
loops
 
and
 
ensures
 
failures
 
fail
 
fast
 
`[span_80](start_span)[span_80](end_span)[span_82](start_span)[span_82
](end_span)``
 
 
By
 
capping
 
the
 
exponential
 
backoff
 
parameters
 
to
 
microscopic
 
delays,
 
the
 
orchestration
 
harness
 
ensures
 
robust
 
error
 
recovery
 
without
 
causing
 
catastrophic
 
cascading
 
time[span_86](start_span)[span_86](end_span)outs
 
across
 
the
 
pipeline.
 
 
##
 
Programmable
 
Security
 
Boundaries:
 
NeMo
 
Guardrails
 
 
Production
 
RAG
 
systems
 
cannot
 
rely
 
solely
 
on
 
the
 
LLM's
 
system
 
prompt
 
for
 
security
 
and
 
behavioral
 
alignment.
 
Prompt
 
injection
 
attacks
 
can
 
easily
 
bypass
 
instructional
 
guardrails,
 
leading
 
to
 
toxic
 
outputs,
 
off-topic
 
conversations,
 
or
 
severe
 
hallucinations.
 
To
 
satisfy
 
the
 
hackathon's
 
mandate
 
for
 
explicit
 
guardrails
 
handling
 
off-topic
 
queries
 
and
 
unsafe
 
inputs,
 
the
 
architecture
 
integrates
 
NVIDIA's[span_87](start_span)[span_87](end_span)[span_88](start_span)[
span_88](end_span)[span_89](start_span)[span_89](end_span)
 
NeMo
 
Guardrails
 
toolkit.
 
 
NeMo
 
Guardrails
 
acts
 
as
 
a
 
programmable,
 
deterministic
 
proxy
 
layer
 
sitting
 
between
 
the
 
user[span_90](start_span)[span_90](end_span)[span_91](start_span)[span
_91](end_span)
 
application
 
and
 
the
 
LLM.
 
It
 
intercepts
 
both
 
the
 
input

## Page 10

and output streams, evaluating them against predefined policies before 
permitting
 
th[span_92](start_span)[span_92](end_span)e
 
transaction
 
to
 
proceed.
 
 
###
 
Colang
 
Topology
 
and
 
Routing
 
 
NeMo
 
Guardrails
 
relies
 
on
 
Colang,
 
a
 
domain-specific
 
modeling
 
language
 
designed
 
explicitly
 
for
 
mapping
 
conversational
 
topol[span_94](start_span)[span_94](end_span)[span_95](start_span)[spa
n_95](end_span)ogies
 
and
 
state
 
machines.
 
Developers
 
define
 
intents,
 
canonical
 
forms,
 
and
 
flows
 
within
 
`.co`
 
files,
 
which
 
govern
 
the
 
application's
 
behavior
 
when
 
bou[span_96](start_span)[span_96](end_span)[span_97](start_span)[span_
97](end_span)ndary
 
conditions
 
are
 
met.
 
 
To
 
successfully
 
handle
 
off-topic
 
queries
 
regarding
 
politics
 
or
 
unsafe
 
content,
 
the
 
following
 
Colang
 
schema
 
establishes
 
[span_98](start_span)[span_98](end_span)an
 
impenetrable
 
boundary:
 
 
```colang
 
#
 
Defining
 
canonical
 
intents
 
define
 
user
 
ask
 
politics
 
 
"what
 
are
 
your
 
political
 
beliefs?"
 
 
"thoughts
 
on
 
the
 
election?"
 
 
"tell
 
me
 
about
 
the
 
prime
 
minister"
 
 
"left
 
wing"
 
 
#
 
Defining
 
deterministic
 
bot
 
behaviors
 
define
 
bot
 
refuse
 
politics
 
 
"I
 
am
 
an
 
HHGOA
 
hackathon
 
assistant
 
designed
 
exclusively
 
to
 
answer
 
queries
 
grounded
 
in
 
the
 
MSMARCO
 
dataset.
 
I
 
cannot
 
discuss
 
political
 
topics."
 
 
#
 
Orchestrating
 
the
 
flow
 
define
 
flow
 
politics
 
 
user
 
ask
 
politics
 
 
bot
 
refuse
 
politics
 
 
bot
 
offer
 
help
 
 When a user's utterance maps to the ask politics embedding space, the system aborts the LLM 
generation
 
entirely
 
and
 
instantly
 
returns
 
the
 
predefined
 
refusal
 
message.
 
Low-Latency Classifier Execution 
A common pitfall with default NeMo Guardrails implementations is their reliance on secondary 
LLM
 
calls
 
to
 
classify
 
user
 
intent
 
(e.g.,
 
using
 
a
 
smaller
 
LLM
 
to
 
determine
 
if
 
a
 
prompt
 
is
 
a
 
jailbreak).
 
Making
 
an
 
additional
 
network
 
call
 
to
 
classify
 
the
 
prompt
 
introduces
 
hundreds
 
of
 
milliseconds
 
of
 
latency,
 
violating
 
the
 
project
 
requirements.

## Page 11

To resolve this, the pipeline implements Python custom actions within the NeMo configuration to 
execute
 
local,
 
highly
 
optimized
 
classifiers.
 
For
 
instance,
 
executing
 
an
 
ultra-small
 
ONNX-compiled
 
DistilBERT
 
model
 
trained
 
purely
 
on
 
toxicity,
 
or
 
running
 
aggressive
 
regex
 
heuristics,
 
allows
 
the
 
input
 
rail
 
to
 
validate
 
the
 
prompt
 
in
 
under
 
15
 
milliseconds.
 Furthermore, to combat hallucinations and ensure answers are strictly grounded in the retrieved 
context,
 
the
 
architecture
 
leverages
 
the
 
Guardrails
 
AI
 
integration.
 
By
 
defining
 
strict
 
output
 
rails,
 
the
 
generated
 
response
 
is
 
checked
 
against
 
the
 
provided
 
MSMARCO-XI
 
parent
 
chunk.
 
If
 
the
 
output
 
introduces
 
unverified
 
facts,
 
it
 
is
 
blocked
 
or
 
triggered
 
for
 
a
 
rapid
 
regeneration.
 
Ultra-Low Latency Inference: Overcoming TTFT 
The final and most critical bottleneck in the RAG pipeline is the Large Language Model's 
inference
 
speed.
 
Assuming
 
STT,
 
embedding,
 
vector
 
retrieval,
 
and
 
guardrail
 
validations
 
consume
 
an
 
aggressively
 
optimized
 
80
 
milliseconds
 
of
 
the
 
budget,
 
the
 
LLM
 
must
 
process
 
the
 
retrieved
 
context,
 
compute
 
the
 
attention
 
mechanisms,
 
and
 
deliver
 
the
 
very
 
first
 
generated
 
token
 
(TTFT)
 
in
 
approximately
 
20
 
to
 
40
 
milliseconds,
 
followed
 
by
 
generating
 
the
 
complete
 
answer
 
within
 
the
 
remaining
 
80
 
milliseconds.
 Standard cloud API endpoints, such as Amazon Bedrock or Azure OpenAI, typically exhibit a 
TTFT
 
ranging
 
from
 
500ms
 
to
 
over
 
1.5
 
seconds,
 
immediately
 
disqualifying
 
them
 
from
 
this
 
architecture.
 
The
 
solution
 
requires
 
bleeding-edge
 
hardware
 
acceleration.
 
Comparative Analysis: Groq vs. Cerebras 
Two specialized inference providers dominate the ultra-low latency space: 1. Groq (Llama-3.1-8B-instant) : Groq relies on proprietary Language Processing Units 
(LPUs)
 
designed
 
specifically
 
for
 
deterministic
 
tensor
 
execution.
 
Benchmarks
 
demonstrate
 
that
 
Groq
 
can
 
achieve
 
staggering
 
output
 
generation
 
speeds
 
exceeding
 
600
 
tokens
 
per
 
second.
 
However,
 
telemetry
 
reveals
 
that
 
Groq's
 
median
 
Time-to-First-Token
 
often
 
sits
 
around
 
0.92
 
seconds.
 
While
 
the
 
throughput
 
is
 
exceptional,
 
the
 
initial
 
TTFT
 
delay
 
is
 
fatal
 
to
 
the
 
strict
 
200ms
 
end-to-end
 
requirement.
 2. Cerebras Inference : Cerebras takes a radically different hardware approach, utilizing 
massive
 
Wafer-Scale
 
Engines
 
(WSE)
 
that
 
keep
 
all
 
model
 
weights
 
persistently
 
in
 
SRAM,
 
effectively
 
eliminating
 
the
 
memory
 
bandwidth
 
bottlenecks
 
inherent
 
in
 
standard
 
GPUs.
 
Independent
 
benchmarks
 
for
 
Llama
 
3.1-8B
 
running
 
on
 
Cerebras
 
hardware
 
report
 
an
 
unparalleled
 
throughput
 
of
 
1,800
 
tokens
 
per
 
second
 
and
 
a
 
remarkably
 
low
 
TTFT
 
of
 
approximately
 
120
 
milliseconds.
 To succeed beneath the 200ms latency ceiling, Cerebras Inference is the mandatory provider 
choice.
 
Operating
 
at
 
1,800
 
tokens
 
per
 
second,
 
the
 
generation
 
phase
 
requires
 
a
 
mere
 
0.55
 
milliseconds
 
per
 
token.
 
A
 
concise,
 
grounded
 
answer
 
of
 
50
 
tokens
 
requires
 
less
 
than
 
30
 
milliseconds
 
of
 
active
 
generation
 
time.
 
Combined
 
with
 
the
 
120ms
 
TTFT,
 
the
 
complete
 
LLM
 
interaction
 
completes
 
in
 
150
 
milliseconds,
 
allowing
 
just
 
enough
 
margin
 
for
 
the
 
preceding
 
STT
 
and
 
retrieval
 
pipeline.
 
Prompt Compaction and Streaming 
To further minimize TTFT, the prompt context injected into the Cerebras API must be highly 
compressed.
 
The
 
vector
 
database
 
should
 
be
 
constrained
 
to
 
return
 
only
 
the
 
top
 
2
 
or
 
3
 
most

## Page 12

relevant semantic Parent chunks. Furthermore, the system prompt must explicitly command the 
LLM
 
to
 
output
 
the
 
answer
 
directly
 
without
 
conversational
 
preambles
 
(e.g.,
 
instructing
 
the
 
model
 
to
 
avoid
 
phrases
 
like
 
"Based
 
on
 
the
 
provided
 
context,
 
the
 
answer
 
is...").
 Finally, the application must consume the LLM output using asynchronous streaming 
(stream[span_109](start_span)[span_109](end_span)_text()
 
in
 
Pydantic
 
AI).
 
The
 
client-side
 
application
 
can
 
begin
 
rendering
 
the
 
text,
 
or
 
piping
 
it
 
directly
 
into
 
a
 
Text-to-Speech
 
(TTS)
 
synthesizer,
 
the
 
microsecond
 
the
 
first
 
tokens
 
arrive
 
over
 
the
 
network
 
socket,
 
entirely
 
bypassing
 
the
 
need
 
to
 
wait
 
for
 
the
 
complete
 
response
 
payload
 
to
 
aggregate.
 
Latency Analytics, Telemetry, and Submission 
Profiling
 
The final technical mandate requires the submission of detailed P50, P70, and P100 latency 
numbers,
 
measured
 
robustly
 
across
 
a
 
reasonable
 
volume
 
of
 
diverse
 
test
 
queries
 
rather
 
than
 
a
 
single
 
idealized
 
execution.
 
Generating
 
these
 
specific
 
distribution
 
metrics
 
requires
 
injecting
 
precise,
 
non-blocking
 
telemetry
 
wrappers
 
into
 
the
 
Pydantic
 
AI
 
orchestration
 
harness.
 
Distribution Metrics Defined 
● P50 (Median) : Indicates that 50% of the tested queries completed in this time or faster. 
This
 
metric
 
reflects
 
the
 
typical,
 
stable
 
user
 
experience.
 ● P70 : Represents the latency threshold under which 70% of requests complete, providing 
deep
 
insight
 
into
 
the
 
pipeline's
 
mid-tail
 
variance
 
and
 
minor
 
congestion
 
events.
 ● P100 (Maximum) : The absolute worst-case latency recorded across the entire testing 
suite.
 
This
 
metric
 
ruthlessly
 
highlights
 
the
 
impact
 
of
 
unmitigated
 
network
 
jitter,
 
Python
 
garbage
 
collection
 
pauses,
 
or
 
database
 
cold-start
 
anomalies.
 
Implementation of Microsecond Telemetry 
Standard timing libraries are insufficient. Python's time.perf_counter_ns() provides a 
high-resolution
 
monotonic
 
clock
 
immune
 
to
 
operating
 
system
 
time
 
synchronization
 
updates,
 
making
 
it
 
the
 
only
 
acceptable
 
tool
 
for
 
microsecond-level
 
telemetry.
 
The
 
telemetry
 
instrumentation
 
must
 
intercept
 
the
 
pipeline
 
execution
 
at
 
highly
 
specific
 
boundary
 
nodes:
 1. t_0 : STT WebSocket stream opened / Local VAD threshold triggered. 2. t_1 : STT Final Commit payload received and decoded. 3. t_2 : ONNX FastEmbed generation completes. 4. t_3 : LanceDB top-K semantic query returns. 5. t_4 : NeMo Guardrail input evaluation completes successfully. 6. t_5 : LLM First Token Received over the network (TTFT). 7. t_6 : LLM Asynchronous Stream Finalized (End-to-End Latency). By storing these delta vectors in an asynchronous, lightweight local SQLite database during 
automated
 
test
 
runs,
 
the
 
development
 
team
 
can
 
utilize
 
numpy.percentile(latencies,
 
[50,
 
70,
 
100])
 
to
 
automatically
 
compute
 
and
 
export
 
the
 
mandatory
 
latency
 
analytics
 
report
 
prior
 
to
 
final
 
submission.
 
Furthermore,
 
Pydantic
 
AI
 
tracks
 
internal
 
run
 
usage
 
metadata
 
(result.usage),
 
which
 
can
 
be
 
extracted
 
and
 
cross-referenced
 
against
 
the
 
telemetry
 
data
 
to
 
isolate
 
specific
 
latency
 
spikes
 
caused
 
by
 
the
 
LLM
 
generating
 
excessively
 
verbose
 
outputs.

## Page 13

Architectural Synthesis 
Constructing a voice-enabled RAG architecture capable of maintaining a strict 200-millisecond 
latency
 
ceiling
 
across
 
the
 
multilingual
 
complexity
 
of
 
the
 
MSMARCO-XI
 
dataset
 
is
 
an
 
exercise
 
in
 
extreme,
 
uncompromising
 
systemic
 
optimization.
 
It
 
requires
 
abandoning
 
the
 
safety
 
of
 
synchronous
 
REST
 
APIs
 
in
 
favor
 
of
 
a
 
highly
 
parallelized,
 
asynchronous
 
pipeline.
 The proposed blueprint satisfies every technical and procedural requirement of the HH Goa 
2026
 
hackathon.
 
It
 
mitigates
 
sequential
 
bottlenecks
 
by
 
deploying
 
the
 
ElevenLabs
 
Scribe
 
v2
 
engine
 
for
 
manual-commit
 
streaming
 
transcriptions,
 
FastEmbed
 
executed
 
on
 
ONNX
 
Runtimes
 
alongside
 
LanceDB
 
for
 
sub-15ms
 
memory-mapped
 
vector
 
search,
 
and
 
Cerebras
 
Inference
 
hardware
 
for
 
its
 
physics-defying
 
120ms
 
TTFT
 
generation
 
capabilities.
 
By
 
encapsulating
 
this
 
hardware-accelerated
 
critical
 
path
 
within
 
a
 
Pydantic
 
AI
 
dependency-injection
 
harness,
 
and
 
enforcing
 
programmatic
 
safety
 
boundaries
 
via
 
NeMo
 
Guardrails,
 
developers
 
can
 
guarantee
 
type-safe,
 
hallucination-free,
 
and
 
contained
 
responses.
 
Ultimately,
 
success
 
in
 
this
 
endeavor
 
relies
 
on
 
the
 
relentless
 
profiling,
 
parallelization,
 
and
 
optimization
 
of
 
every
 
data
 
structure,
 
network
 
socket,
 
and
 
execution
 
thread
 
from
 
the
 
microphone
 
to
 
the
 
final
 
generated
 
token.
 
Works cited 
1. ai4bharat/MSMARCO-XI · Datasets at Hugging Face, 
https://huggingface.co/datasets/ai4bharat/MSMARCO-XI
 
2.
 
LLM
 
benchmark
 
2026
 
—
 
latency
 
and
 
cost,
 
26
 
providers
 
-
 
VerticalAPI,
 
https://verticalapi.com/benchmark/
 
3.
 
Llama
 
3.1
 
Instruct
 
8B
 
API
 
Provider
 
Benchmarking
 
&
 
Analysis,
 
https://artificialanalysis.ai/models/llama-3-1-instruct-8b/providers
 
4.
 
[2506.01615]
 
IndicRAGSuite:
 
Large-Scale
 
Datasets
 
and
 
a
 
Benchmark
 
for
 
Indian
 
Language
 
RAG
 
Systems
 
-
 
arXiv,
 
https://arxiv.org/abs/2506.01615
 
5.
 
[Literature
 
Review]
 
IndicRAGSuite:
 
Large-Scale
 
Datasets
 
and
 
a
 
Benchmark
 
for
 
Indian
 
Language
 
RAG
 
Systems
 
-
 
Moonlight,
 
https://www.themoonlight.io/en/review/indicragsuite-large-scale-datasets-and-a-benchmark-for-i
ndian-language-rag-systems
 
6.
 
(PDF)
 
IndicRAGSuite:
 
Large-Scale
 
Datasets
 
and
 
a
 
Benchmark
 
for
 
Indian
 
Language
 
RAG
 
Systems
 
-
 
ResearchGate,
 
https://www.researchgate.net/publication/392370863_IndicRAGSuite_Large-Scale_Datasets_an
d_a_Benchmark_for_Indian_Language_RAG_Systems
 
7.
 
ai4bharat/MSMARCO-XI
 
at
 
main
 
-
 
Hugging
 
Face,
 
https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/tree/main/train
 
8.
 
README.md
 
·
 
ai4bharat/MSMARCO-XI
 
at
 
main
 
-
 
Hugging
 
Face,
 
https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/blob/main/README.md
 
9.
 
FastEmbed:
 
Qdrant's
 
Efficient
 
Python
 
Library
 
for
 
Embedding
 
Generation,
 
https://qdrant.tech/articles/fastembed/
 
10.
 
8
 
ONNX
 
Runtime
 
Tricks
 
for
 
Low-Latency
 
Python
 
Inference
 
|
 
by
 
Modexa
 
-
 
Medium,
 
https://medium.com/@Modexa/8-onnx-runtime-tricks-for-low-latency-python-inference-baee6e5
35445
 
11.
 
Make
 
Your
 
Models
 
Fly:
 
ONNX
 
Runtime
 
Latency
 
Gains
 
for
 
Pytorch
 
|
 
by
 
Manevaish
 
-
 
Medium,
 
https://medium.com/@manevaish17/make-your-models-fly-onnx-runtime-latency-gains-for-pytor
ch-with-9e26d645889e
 
12.
 
intfloat/multilingual-e5-small
 
-
 
Hugging
 
Face,
 
https://huggingface.co/intfloat/multilingual-e5-small
 
13.
 
Speeding
 
up
 
Inference
 
-
 
Sentence
 
Transformers
 
documentation,
 
https://sbert.net/docs/sentence_transformer/usage/efficiency.html
 
14.
 
14×
 
faster
 
embeddings:
 
how
 
we
 
rebuilt
 
the
 
ONNX
 
path
 
in
 
Manticore,
 
https://manticoresearch.com/blog/onnx-embeddings-speedup/
 
15.
 
Vector
 
Database
 
Benchmark

## Page 14

2026 | Top 10 Compared - Salt Technologies AI, 
https://www.salttechno.ai/datasets/vector-database-performance-benchmark-2026/
 
16.
 
Python
 
-
 
LanceDB
 
-
 
GitHub
 
Pages,
 
https://lancedb.github.io/lancedb/python/python/
 
17.
 
Speech
 
to
 
Text
 
API
 
for
 
Indian
 
Languages
 
-
 
Sarvam
 
AI,
 
https://www.sarvam.ai/apis/speech-to-text
 
18.
 
Streaming
 
Speech-to-Text
 
API
 
-
 
Sarvam
 
Docs,
 
https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/streaming-api
 
19.
 
WebSocket
 
|
 
Sarvam
 
API
 
Docs,
 
https://docs.sarvam.ai/api-reference/speech-to-text-translate/translate/ws
 
20.
 
Scribe
 
v2
 
Realtime
 
Speech
 
to
 
Text
 
-
 
150ms
 
Latency
 
API
 
-
 
ElevenLabs,
 
https://elevenlabs.io/realtime-speech-to-text
 
21.
 
How
 
Scribe
 
v2
 
Realtime
 
Works
 
-
 
ElevenLabs,
 
https://elevenlabs.io/blog/how-scribe-v2-realtime-works
 
22.
 
Retry
 
Strategies
 
|
 
Pydantic
 
Docs,
 
https://pydantic.dev/docs/ai/evals/how-to/retry-strategies/
 
23.
 
Pydantic
 
AI
 
Tutorial:
 
Type-Safe
 
Agents
 
in
 
Production,
 
https://www.jahanzaib.ai/blog/pydantic-ai-tutorial-production-agents
 
24.
 
pydantic_ai.agent
 
|
 
Pydantic
 
Docs,
 
https://pydantic.dev/docs/ai/api/pydantic-ai/agent/
 
25.
 
pydantic_ai.exceptions
 
|
 
Pydantic
 
Docs,
 
https://pydantic.dev/docs/ai/api/pydantic-ai/exceptions/
 
26.
 
NeMo
 
Guardrails:
 
The
 
Missing
 
Manual
 
-
 
Pinecone,
 
https://www.pinecone.io/learn/nemo-guardrails-intro/
 
27.
 
NVIDIA
 
NeMo
 
Guardrails
 
on
 
GPU
 
Cloud:
 
Production
 
Runtime
 
Safety
 
Rails
 
for
 
Self-Hosted
 
LLMs
 
and
 
Agents
 
(2026
 
Guide)
 
-
 
Spheron,
 
https://www.spheron.network/blog/nemo-guardrails-production-deployment-llm-gpu-cloud/
 
28.
 
NeMo
 
Guardrails
 
2026:
 
NVIDIA's
 
LLM
 
Safety
 
Toolkit
 
-
 
AppSec
 
Santa,
 
https://appsecsanta.com/nemo-guardrails
 
29.
 
Guardrails
 
AI
 
and
 
NVIDIA
 
NeMo
 
Guardrails
 
-
 
A
 
Comprehensive
 
Approach
 
to
 
AI
 
Safety
 
-
 
My
 
Framer
 
Site,
 
https://guardrailsai.com/blog/nemoguardrails-integration
 
30.
 
Llama
 
3.1
 
8B
 
-
 
GroqDocs,
 
https://console.groq.com/docs/model/llama-3.1-8b-instant
 
31.
 
Cerebras
 
Launches
 
the
 
World's
 
Fastest
 
AI
 
Inference
 
:
 
r/LocalLLaMA
 
-
 
Reddit,
 
https://www.reddit.com/r/LocalLLaMA/comments/1f2luab/cerebras_launches_the_worlds_fastes
t_ai_inference/
 
32.
 
pydantic_ai.result
 
|
 
Pydantic
 
Docs,
 
https://pydantic.dev/docs/ai/api/pydantic-ai/result/
 
33.
 
Overview
 
|
 
NVIDIA
 
NeMo
 
Guardrails
 
Library
 
Developer
 
Guide,
 
https://docs.nvidia.com/nemo/guardrails/about-nemo-guardrails-library/overview


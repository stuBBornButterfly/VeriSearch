"""Command line entry points for the scripts in `scripts/`.

**Why this file exists, given that PROJECT.md section 4 does not list it.**

Section 4 names five shell scripts. A shell script that decides anything is
outside every standard in section 3: bash has no types, `mypy` never sees it,
`ruff` barely does, and `pytest` cannot drive it. And these scripts decide
things that matter - which index a report was measured against, whether a sweep
is complete, whether an index is about to be overwritten.

`files = ["verisearch"]` in `pyproject.toml` is the boundary mypy enforces, and
`scripts/` is outside it. Pointing mypy at `scripts/00_setup_check.py` today
reports five errors, so that is not a boundary this PR can simply move.

So the decisions live here, inside the checked package, and each `.sh` file is a
wrapper: `set -euo pipefail`, defaults, and one `python -m verisearch.cli` call.

Every command returns an exit code and never calls `sys.exit`, so a test can
drive it. Expected failures print one line to stderr; a traceback reaching the
user means a bug here, not bad input.

Owner: Ayesha.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn
from urllib.parse import urlsplit

from verisearch.config import (
    DEFAULT_CONFIG_PATH,
    Config,
    ConfigError,
    load_config,
    load_sweep,
    sweep_points,
)
from verisearch.data.build_corpus import load_corpus, summarize_corpus
from verisearch.data.datasets import (
    DATASET_SPECS,
    DataError,
    Split,
    load_jsonl,
    spec_for,
    write_jsonl,
)
from verisearch.data.prepare import (
    COVERAGE_FILENAME,
    MANIFEST_FILENAME,
    assemble,
    download_rows,
    read_dataset,
    write_prepared,
)
from verisearch.env.episode import EpisodeConfig
from verisearch.eval.baselines import (
    BaselineKind,
    EvalContext,
    EvalError,
    baseline,
    check_comparable,
    context_for,
    examples_fingerprint,
)
from verisearch.eval.execute import (
    RunIdentity,
    check_serving,
    now,
    retrieval_mismatch,
    run_and_write,
)
from verisearch.eval.frontier import (
    Frontier,
    diagnose,
    frontier_table,
    load_sweep_results,
    pareto_frontier,
)
from verisearch.eval.harness import (
    REPORT_JSON,
    RESULTS_JSONL,
    EvalRun,
    aggregate,
    compare_runs,
    load_run,
    read_results,
    write_report,
)
from verisearch.eval.policy import PolicyError, Sampling, VllmHttpPolicy
from verisearch.eval.regression import RegressionStatus, check_regression, regression_set
from verisearch.eval.runners import runner_for
from verisearch.retrieval.checks import (
    BGE_QUERY_INSTRUCTION,
    CheckError,
    EfPoint,
    InstructionPoint,
    PrefixedQueries,
    RetrievalCheckReport,
    distinct_page_rate,
    gold_page_recall,
    sample_examples,
)
from verisearch.retrieval.client import InMemoryDocStore, RetrievalError
from verisearch.retrieval.embedder import DEFAULT_BATCH_SIZE, EmbedderError, EmbedderSpec
from verisearch.retrieval.index import (
    DEFAULT_EF_CONSTRUCTION,
    DEFAULT_EF_SEARCH,
    DEFAULT_HNSW_M,
    BruteForceIndex,
    IndexMeta,
    VectorIndexError,
    check_compatible,
    load_meta,
)
from verisearch.serve.benchmark import BenchError, HttpPolicyClient, run_benchmark, write_bench
from verisearch.serve.server import ServeError
from verisearch.train.grpo import RESOLVED_CONFIG_FILENAME

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray

    from verisearch.data.datasets import QAExample
    from verisearch.retrieval.embedder import SentenceTransformerEmbedder
    from verisearch.retrieval.index import PersistentIndex

# PROJECT.md section 5. Repeated here as the CLI default rather than imported
# from a config section that does not exist yet - `TODO` in index.py tracks
# moving the retrieval constants into configs/base.yaml.
DEFAULT_EMBEDDER_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDER_DIM = 384

CONTEXT_FILENAME = "context.json"
# Where `vllm serve` listens: :8000 is the retrieval service's (05_serve_bench.sh).
DEFAULT_POLICY_URL = "http://127.0.0.1:8001"

# Every expected failure in this module is one of these. Anything else is a bug
# and should reach the user as a traceback rather than a tidy message.
_EXPECTED = (
    BenchError,
    ConfigError,
    DataError,
    EmbedderError,
    EvalError,
    RetrievalError,
    ServeError,
    VectorIndexError,
    OSError,
)


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def _spec_from_args(args: argparse.Namespace) -> EmbedderSpec:
    """Build the embedder spec the index will be fingerprinted with.

    Every field here changes the vectors, which is why `EmbedderSpec` exists and
    why its fingerprint is written into the index. A flag typo produces a
    different fingerprint, which is loud; a flag typo that did *not* change the
    fingerprint would be silent, which is why `batch_size` is excluded from it.
    """
    instruction: str | None = args.query_instruction
    model: str = args.model
    dim: int = args.dim
    batch_size: int = args.batch_size
    normalize: bool = not args.no_normalize
    return EmbedderSpec(
        model_name=model,
        dim=dim,
        normalize=normalize,
        query_instruction=instruction,
        batch_size=batch_size,
    )


def _load_embedder(  # pragma: no cover - needs [retrieval]
    spec: EmbedderSpec,
) -> SentenceTransformerEmbedder:
    """Construct the real embedder. The one line in this module that needs torch.

    Isolated so that everything above and below it - argument resolution, the
    overwrite guard, the corpus load, the stats, the index write - is exercised
    by `tests/test_cli.py` without the extra installed.
    """
    from verisearch.retrieval.embedder import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(spec)


def prepare_data(args: argparse.Namespace) -> int:
    """`scripts/00_prepare_data.sh`. Download, split, build the corpus, check coverage.

    The step before `01_build_index.sh`, and the only one that needs the
    network. `--plan` names what would be downloaded and stops before any of
    it, so it needs neither the network nor the `[data]` extra.

    Exits 1, after writing everything, when a supporting title has no document
    in the corpus - the files exist for diagnosis, but recall on them is capped
    and the exit code says so. Same convention as `frontier` and `serve-bench`.
    It names the questions affected; `coverage_gaps.json` lists every one.
    """
    out_dir = Path(args.out)
    # argparse `choices` has already refused an unknown name.
    specs = [spec_for(name) for name in args.datasets]

    for spec in specs:
        name = f"{spec.hf_path}" + (f" ({spec.hf_name})" if spec.hf_name else "")
        corpus = f"corpus from {spec.context_key!r}" if spec.context_key else "no paragraphs"
        print(f"{spec.name:<16} {name}  splits {', '.join(spec.hf_splits)}  {corpus}")
    print(f"seed        {args.seed}")
    print(f"limit       {args.limit if args.limit is not None else 'none - the full pool'}")
    print(f"out         {out_dir}")

    if args.plan:
        print("\nplan only, nothing downloaded or written.")
        return 0
    if (out_dir / MANIFEST_FILENAME).exists() and not args.force:
        return _fail(
            f"{out_dir} already holds a finished build. Every eval context and index built "
            f"from it fingerprints these files; pass --force to rebuild anyway."
        )

    try:
        parts = [read_dataset(download_rows(spec, args.limit), spec) for spec in specs]
        prepared = assemble(parts, seed=args.seed, limit=args.limit)
    except _EXPECTED as exc:
        return _fail(str(exc))

    print(f"\n{prepared.manifest.summary()}")
    for path in write_prepared(prepared, out_dir):
        print(f"wrote {path}")

    manifest = prepared.manifest
    problems = manifest.problems()
    for problem in problems:
        print(f"not usable as-is - {problem}", file=sys.stderr)
    if manifest.questions_missing_evidence:
        # Which questions, not only how many: reading a trajectory that looks
        # unanswerable, this is how to tell the policy from the data.
        shown = ", ".join(manifest.questions_missing_evidence_sample[:5])
        print(
            f"questions affected: {manifest.questions_missing_evidence}, e.g. {shown}. "
            f"Every id, with what it is missing: {out_dir / COVERAGE_FILENAME}",
            file=sys.stderr,
        )
    return 1 if problems else 0


def build_index(args: argparse.Namespace) -> int:
    """`scripts/01_build_index.sh`. Corpus JSONL in, index directory out."""
    corpus_path = Path(args.corpus)
    out_dir = Path(args.out)
    spec = _spec_from_args(args)

    if (out_dir / "meta.json").is_file() and not args.force:
        # The guard worth having. An index overwritten partway through a sweep
        # invalidates every report that already cited its fingerprint, and the
        # reports stay on disk looking perfectly valid.
        return _fail(
            f"{out_dir} already holds an index. Overwriting it invalidates every report "
            f"that cites its fingerprint, and those reports will not notice. Pass --force "
            f"if that is what you mean, or build into a new directory."
        )

    try:
        docs = load_corpus(corpus_path)
        stats = summarize_corpus(docs)
        # Built and discarded: it refuses a duplicate doc_id, which would make
        # every hit on that id resolve by read order. Cheaper to find now than
        # after embedding the whole corpus.
        store = InMemoryDocStore.from_records(docs)
    except _EXPECTED as exc:
        return _fail(str(exc))

    print(f"corpus      {corpus_path} ({len(docs)} docs, {len(store)} unique ids)")
    print(
        f"lengths     min {stats.min_chars}, median {stats.median_chars}, "
        f"p95 {stats.p95_chars}, max {stats.max_chars} chars"
    )
    print(f"embedder    {spec.model_name} dim={spec.dim} fingerprint={spec.fingerprint}")
    print(f"index       {args.index_type} -> {out_dir}")

    if args.plan:
        print("\nplan only, nothing written. Drop --plan to build.")
        return 0

    return _embed_and_save(args, [doc.doc_id for doc in docs], [doc.text for doc in docs], spec)


def _embed_and_save(  # pragma: no cover - needs the [retrieval] extra
    args: argparse.Namespace,
    doc_ids: list[str],
    texts: list[str],
    spec: EmbedderSpec,
) -> int:
    """Embed the corpus and write the index. The only part that needs torch.

    Split out so the pragma covers exactly the lines that cannot run in CI.
    Everything above it in `build_index` - the overwrite guard, the corpus load,
    the duplicate-id check, the stats, the fingerprint - is tested.
    """
    out_dir = Path(args.out)
    try:
        embedder = _load_embedder(spec)
        vectors = embedder.encode_passages(texts)
        index = _build(args, vectors, doc_ids, spec)
        index.save(out_dir)
    except _EXPECTED as exc:
        return _fail(str(exc))

    print(f"\nwrote {out_dir}")
    print(f"fingerprint {spec.fingerprint} - every eval run must report this one")
    return 0


def _build(  # pragma: no cover - only reached once vectors exist
    args: argparse.Namespace,
    vectors: NDArray[np.float32],
    doc_ids: list[str],
    spec: EmbedderSpec,
) -> PersistentIndex:
    if args.index_type == "hnsw":
        from verisearch.retrieval.index import FaissHnswIndex

        return FaissHnswIndex.build(
            vectors,
            doc_ids,
            spec,
            m=args.hnsw_m,
            ef_construction=args.ef_construction,
            ef_search=args.ef_search,
        )
    return BruteForceIndex.build(vectors, doc_ids, spec)


def serve_retrieval(args: argparse.Namespace) -> int:
    """Serve a built index over HTTP: what real training and the policy server search.

    Training's `HttpRetriever` calls `retrieval.service_url`, so the address is
    read from that URL rather than from a second copy here that could drift
    from it. The embedder flags must describe the index: they are checked
    against its `meta.json` before anything is loaded, because a mismatch would
    otherwise serve plausible nonsense for a whole training run.
    """
    index_dir = Path(args.index)
    corpus_path = Path(args.corpus)
    spec = _spec_from_args(args)
    try:
        config = load_config(*args.config)
        host, port = _host_and_port(config.retrieval.service_url)
        meta = load_meta(index_dir)
        check_compatible(meta, spec)
    except _EXPECTED as exc:
        return _fail(str(exc))
    if not corpus_path.is_file():
        return _fail(f"corpus file not found: {corpus_path}")

    print(f"index       {index_dir} ({meta.index_type}, {meta.n_vectors} vectors)")
    print(f"embedder    {meta.embedder_model} fingerprint={meta.embedder_fingerprint}")
    print(f"corpus      {corpus_path} fingerprint={meta.corpus_fingerprint}")
    ef_search = config.retrieval.ef_search
    built = "" if meta.ef_search is None else f" (index built with {meta.ef_search})"
    print(f"efSearch    {ef_search if ef_search is not None else meta.ef_search}{built}")
    max_chars = config.retrieval.max_passage_chars
    print(f"passages    {'whole' if max_chars is None else f'cut at {max_chars} characters'}")
    print(f"serving     http://{host}:{port} (retrieval.service_url)")

    if args.plan:
        print("\nplan only, nothing started. Drop --plan to serve.")
        return 0

    return _serve(index_dir, corpus_path, spec, meta, host, port, ef_search, max_chars)


def _host_and_port(url: str, key: str = "retrieval.service_url") -> tuple[str, int]:
    """`http://host:port` from the config, or a ConfigError naming the value."""
    parts = urlsplit(url)
    if parts.scheme != "http" or not parts.hostname or parts.port is None:
        raise ConfigError(f"{key} must look like http://host:port, got {url!r}")
    return parts.hostname, parts.port


def _serve(  # pragma: no cover - needs the [retrieval] extra and a built index
    index_dir: Path,
    corpus_path: Path,
    spec: EmbedderSpec,
    meta: IndexMeta,
    host: str,
    port: int,
    ef_search: int | None,
    max_chars: int | None,
) -> int:
    """Load the index, the documents and the embedder, then block serving.

    Every decision is above, in `serve_retrieval`; this is the loading and the
    server loop, which CI cannot run.
    """
    import uvicorn

    from verisearch.retrieval.client import LocalRetriever, load_doc_store
    from verisearch.retrieval.index import FaissHnswIndex, load_index
    from verisearch.retrieval.service import create_app

    try:
        index = load_index(index_dir, spec)
        in_force: int | None = None
        if isinstance(index, FaissHnswIndex):
            if ef_search is not None:
                index.set_ef_search(ef_search)
            in_force = index.ef_search
        retriever = LocalRetriever(
            index, _load_embedder(spec), load_doc_store(corpus_path), max_chars=max_chars
        )
    except _EXPECTED as exc:
        return _fail(str(exc))
    print(f"ready       {retriever.n_docs} documents, efSearch {in_force}", flush=True)
    app = create_app(
        retriever, meta, retriever.n_docs, ef_search=in_force, max_passage_chars=max_chars
    )
    uvicorn.run(app, host=host, port=port)
    return 0


def retrieval_check(args: argparse.Namespace) -> int:
    """C1: measure the built index before any result depends on it.

    HNSW recall against exact search at each `--ef`, at depth k and at the
    one-passage-per-page depth; the BGE query instruction on and off; and the
    rate of searches returning k distinct pages. See `retrieval/checks.py`.
    """
    index_dir = Path(args.index)
    corpus_path = Path(args.corpus)
    spec = _spec_from_args(args)
    try:
        config = load_config(*args.config)
        meta = load_meta(index_dir)
        check_compatible(meta, spec)
        if not corpus_path.is_file():
            raise CheckError(f"corpus file not found: {corpus_path}")
        if args.k < 1 or any(ef < 1 for ef in args.ef):
            raise CheckError(f"k and every --ef must be at least 1, got k={args.k}, ef={args.ef}")
        sample = sample_examples(load_jsonl(Path(args.examples)), args.n, args.seed)
    except (*_EXPECTED, CheckError) as exc:
        return _fail(str(exc))

    print(f"index       {index_dir} ({meta.index_type}, {meta.n_vectors} vectors)")
    print(f"retriever   {meta.retriever_fingerprint}")
    print(f"questions   {len(sample)} from {args.examples} (seed {args.seed})")
    configured = config.retrieval.ef_search or meta.ef_search or args.ef[0]
    print(f"efSearch    {' '.join(str(ef) for ef in args.ef)} (configured {configured})")
    print(f"output      {args.out}")
    if args.plan:
        print("\nplan only, nothing measured. Drop --plan to run the checks.")
        return 0
    return _measure_retrieval(args, index_dir, corpus_path, spec, meta, configured, sample)


def _measure_retrieval(  # pragma: no cover - needs faiss, the embedder and the real index
    args: argparse.Namespace,
    index_dir: Path,
    corpus_path: Path,
    spec: EmbedderSpec,
    meta: IndexMeta,
    configured: int,
    sample: Sequence[QAExample],
) -> int:
    """Load, time and count. Every number is decided in `retrieval/checks.py`.

    Gold-page recall and distinct pages are measured at the configured
    efSearch, the depth the service searches with.
    """
    import time

    from verisearch.retrieval.client import LocalRetriever, load_doc_store
    from verisearch.retrieval.index import FaissHnswIndex, load_index, recall_against_oracle

    index = load_index(index_dir, spec)
    if not isinstance(index, FaissHnswIndex):
        return _fail(f"{index_dir} is a {meta.index_type} index; these checks measure HNSW")
    embedder = _load_embedder(spec)
    docs = load_doc_store(corpus_path)
    questions = [example.question for example in sample]
    queries = embedder.encode_queries(questions)
    oracle = BruteForceIndex(index.vectors(), index.doc_ids, meta)
    depth = args.k * docs.max_versions_per_page

    points: list[EfPoint] = []
    for ef in args.ef:
        index.set_ef_search(ef)
        for at in sorted({args.k, depth}):
            start = time.perf_counter()
            index.search(queries, at)
            elapsed = time.perf_counter() - start
            recall = recall_against_oracle(index, oracle, queries, at)
            points.append(
                EfPoint(
                    ef_search=ef,
                    depth=at,
                    recall_vs_exact=recall,
                    ms_per_query=1000 * elapsed / len(questions),
                )
            )
    index.set_ef_search(configured)

    instruction: list[InstructionPoint] = []
    distinct = 0.0
    for prefix in (None, BGE_QUERY_INSTRUCTION):
        query_embedder = embedder if prefix is None else PrefixedQueries(embedder, prefix)
        results = LocalRetriever(index, query_embedder, docs).search_batch(questions, args.k)
        instruction.append(
            InstructionPoint(
                query_instruction=prefix, gold_page_recall=gold_page_recall(results, sample)
            )
        )
        if prefix is None:
            distinct = distinct_page_rate(results, args.k)

    report = RetrievalCheckReport(
        retriever_fingerprint=meta.retriever_fingerprint,
        examples=str(args.examples),
        n_queries=len(sample),
        seed=args.seed,
        k=args.k,
        one_per_page_depth=depth,
        configured_ef_search=configured,
        ef=tuple(points),
        instruction=tuple(instruction),
        distinct_page_rate=distinct,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(report.table() + "\n", encoding="utf-8")
    print(report.table())
    print(f"\nwrote {out} and {out.with_suffix('.md')}")
    return 0


def train_sample(args: argparse.Namespace) -> int:
    """The questions GRPO trains on, written as an eval set.

    Baseline 4 (SFT-only) learns from baseline 3's successes on these, so the
    two trained systems see the same questions. Drawn by GRPO's own
    `load_question_set`, with the config's seed, so it is the same draw.
    """
    from verisearch.train.grpo import TrainError, load_question_set

    try:
        config = load_config(*args.config)
        drawn = load_question_set(args.questions, per_file=args.per_file, seed=config.seed)
        wanted = {question.question_id: i for i, question in enumerate(drawn)}
        found = [
            e for path in args.questions for e in load_jsonl(Path(path)) if e.question_id in wanted
        ]
        if len(found) != len(wanted):
            raise DataError(f"found {len(found)} of the {len(wanted)} drawn questions in the files")
        found.sort(key=lambda example: wanted[example.question_id])
    except (*_EXPECTED, TrainError) as exc:
        return _fail(str(exc))

    print(f"questions   {len(found)} ({args.per_file} from each of {len(args.questions)} files)")
    print(f"seed        {config.seed}")
    print(f"output      {args.out}")
    if args.plan:
        print("\nplan only, nothing written.")
        return 0
    write_jsonl(found, Path(args.out))
    print(f"\nwrote {args.out}")
    return 0


def policy_server_command(
    config: Config,
    adapters: Sequence[tuple[str, Path]],
    *,
    vllm: str,
    port: int,
    gpu_memory: float,
) -> list[str]:
    """The `vllm serve` command eval-run and the serving benchmark talk to.

    The base model is served under its repo name, which is `eval-run`'s default
    `--model`, and each adapter under its run name, which is what `04_sweep.sh`
    passes as `--model`. The context length is training's, so an episode that
    fit in training fits here.
    """
    from verisearch.train.grpo import CONTEXT_TOKENS

    command = [vllm, "serve", config.model.policy_repo, "--port", str(port)]
    command += ["--max-model-len", str(CONTEXT_TOKENS), "--seed", str(config.seed)]
    command += ["--gpu-memory-utilization", f"{gpu_memory:g}"]
    # vLLM's own neutral defaults, not the model's generation_config.json. By
    # default `vllm serve` adopts the latter, which for Qwen2.5-Instruct means
    # repetition_penalty 1.1, top_k 20, top_p 0.8 on every request that does not
    # override them. Eval's requests set temperature and top_p only, so the
    # penalty leaked in, and training (TRL's explicit SamplingParams) never had
    # it: eval decoded differently from training. Found 2026-12-25 in vLLM's
    # startup warning. The request alone now decides how the policy samples.
    command += ["--generation-config", "vllm"]
    if adapters:
        command += ["--enable-lora", "--max-loras", str(len(adapters))]
        command += ["--max-lora-rank", str(config.lora.r), "--lora-modules"]
        command += [f"{name}={path}" for name, path in adapters]
    return command


# vLLM's default sampler is flashinfer's, which JIT-compiles its top-k/top-p
# kernel on first use and so needs nvcc. A machine with only the driver and the
# wheels' CUDA runtime (the 12 GB PC) has none: `vllm serve` died in its startup
# warm-up, 2026-12-25. Off, vLLM samples with its own kernel from the same
# distribution. Training never reaches that path: TRL's requests carry no
# top-k/top-p. Set the variable yourself to override.
POLICY_SERVER_ENV = {"VLLM_USE_FLASHINFER_SAMPLER": "0"}


def policy_server_env(environ: Mapping[str, str]) -> dict[str, str]:
    """`environ` with POLICY_SERVER_ENV's defaults filled in, never overriding."""
    return {**POLICY_SERVER_ENV, **environ}


def trained_adapters(checkpoints: Path) -> list[tuple[str, Path]]:
    """Every finished training run under `checkpoints`, by directory name.

    Finished means its adapter was written; a run that died has only its
    resolved config, and is left out rather than served half-made.
    """
    from verisearch.train.grpo import ADAPTER_DIRNAME

    if not checkpoints.is_dir():
        return []
    found = []
    for run in sorted(checkpoints.iterdir()):
        adapter = run / ADAPTER_DIRNAME
        if (adapter / "adapter_config.json").is_file():
            found.append((run.name, adapter))
    return found


def serve_policy(args: argparse.Namespace) -> int:
    """Serve the base model and every trained adapter: what eval-run calls."""
    try:
        config = load_config(*args.config)
        if not 0.0 < args.gpu_memory <= 0.95:
            raise ConfigError(f"--gpu-memory must be in (0, 0.95], got {args.gpu_memory}")
    except _EXPECTED as exc:
        return _fail(str(exc))
    adapters = trained_adapters(Path(args.checkpoints))
    vllm = str(Path(sys.executable).with_name("vllm"))
    command = policy_server_command(
        config, adapters, vllm=vllm, port=args.port, gpu_memory=args.gpu_memory
    )
    print(f"base        {config.model.policy_repo}")
    for name, path in adapters:
        print(f"adapter     {name} = {path}")
    print(f"command     {' '.join(command)}")
    env = policy_server_env(os.environ)
    for key in POLICY_SERVER_ENV:
        print(f"env         {key}={env[key]}")
    if args.plan:
        print("\nplan only, nothing started. Drop --plan to serve.")
        return 0
    return _exec(command, env)  # pragma: no cover - replaces this process with vllm


def _exec(command: Sequence[str], env: Mapping[str, str]) -> NoReturn:  # pragma: no cover
    os.execve(command[0], list(command), dict(env))


def serve_api(args: argparse.Namespace) -> int:
    """The policy server, `serve/server.py`, at `serve.url`: what serve-bench measures.

    One request is one episode of the loop eval runs, against `vllm serve` (as
    `serve-policy` starts it) and the retrieval service. A trained adapter is
    checked the way eval-run checks one - its base model, search budget and
    prompt format must be this config's - before anything listens, so the
    benchmark cannot time a policy fed input it never trained on.
    """
    try:
        config = load_config(*args.config)
        host, port = _host_and_port(config.serve.url, "serve.url")
        if (args.model is None) != (args.checkpoint is None):
            raise EvalError(
                "--model and --checkpoint go together: the adapter's served name, and the "
                "training output directory its config is checked against"
            )
        if args.checkpoint is not None:
            _checkpoint_lambda(BaselineKind.TRAINED, args.checkpoint, config)
        episode = EpisodeConfig.from_config(config)
    except _EXPECTED as exc:
        return _fail(str(exc))
    model = args.model if args.model is not None else config.model.policy_repo
    print(f"policy      {model} at {args.policy_url}")
    print(f"adapter     {args.checkpoint if args.checkpoint is not None else '- (base model)'}")
    print(f"retrieval   {config.retrieval.service_url}")
    print(f"episode     budget {episode.search_budget}, top_k {episode.top_k}, ", end="")
    print(f"{episode.prompt_format.value} prompts")
    print(f"serving     http://{host}:{port} (serve.url)")
    if args.plan:
        print("\nplan only, nothing started. Drop --plan to serve.")
        return 0
    return _serve_api(args, config, episode, model, host, port)  # pragma: no cover


def _serve_api(  # pragma: no cover - needs fastapi, vllm serve and the retrieval service
    args: argparse.Namespace,
    config: Config,
    episode: EpisodeConfig,
    model: str,
    host: str,
    port: int,
) -> int:
    """Build the runner and the health report, then block serving. Wiring only."""
    import subprocess

    import uvicorn

    from verisearch.retrieval.client import HttpRetriever
    from verisearch.serve.server import (
        EpisodeLoopRunner,
        create_app,
        handle_health,
        hardware_line,
    )

    try:
        retriever = HttpRetriever(config.retrieval.service_url)
        mismatch = retrieval_mismatch(
            retriever.health(),
            ef_search=config.retrieval.ef_search,
            max_passage_chars=config.retrieval.max_passage_chars,
        )
        if mismatch is not None:
            raise EvalError(f"{mismatch}. Restart serve-retrieval with this config.")
        policy = VllmHttpPolicy(args.policy_url, model, sampling=Sampling())
    except (*_EXPECTED, PolicyError) as exc:
        return _fail(str(exc))
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
    except OSError:
        smi = None
    health = handle_health(
        policy=config.model.policy_repo,
        adapter=args.checkpoint,
        hardware=hardware_line(smi),
        config_fingerprint=config.fingerprint,
    )
    print(f"hardware    {health.hardware}", flush=True)
    app = create_app(EpisodeLoopRunner(policy, retriever, episode), health)
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


def eval_run(args: argparse.Namespace) -> int:
    """Run one system over an eval set: the step that writes `results.jsonl`.

    Section 8's "identical eval sets with the identical retriever" is checked
    before a single episode runs: the examples must be the ones `context.json`
    names, the episode's `top_k` must be the context's, and (once running) the
    service must be serving the index the context names.
    """
    kind = BaselineKind(args.kind)
    try:
        config = load_config(*args.config)
        context = EvalContext.model_validate_json(Path(args.context).read_text(encoding="utf-8"))
        examples = load_jsonl(Path(args.examples))
        named = context_for(
            [example.question_id for example in examples],
            dataset=context.dataset,
            split=context.split,
            retriever_fingerprint=context.retriever_fingerprint,
            k=context.k,
        )
        check_comparable(context, named)
        episode = EpisodeConfig.from_config(config)
        if episode.top_k != context.k:
            raise EvalError(
                f"episodes retrieve top_k={episode.top_k} but the context was built for "
                f"k={context.k}; precision@k would describe a different search"
            )
        trained_lambda = _checkpoint_lambda(kind, args.checkpoint, config)
        model = _served_model(kind, args.model, config)
    except (*_EXPECTED, ValueError) as exc:
        return _fail(str(exc))

    print(f"system      {kind.value} ({baseline(kind).label})")
    print(f"examples    {args.examples} ({len(examples)}, {context.dataset} {context.split})")
    print(f"retriever   {context.retriever_fingerprint}, k={context.k}")
    print(f"policy      {model} at {args.policy_url}")
    if args.checkpoint:
        lam = "-" if trained_lambda is None else f"{trained_lambda:g}"
        print(f"checkpoint  {args.checkpoint} (trained at lambda={lam})")
    print(f"scorer      {config.faithfulness.nli_model} on {args.nli_device}")
    print(f"workers     {args.workers}")
    print(f"output      {args.out_dir}")
    if args.plan:
        print("\nplan only, nothing run. Drop --plan to evaluate.")
        return 0

    return _execute(args, kind, config, context, examples, episode, model, trained_lambda)


def _checkpoint_lambda(kind: BaselineKind, checkpoint: str | None, config: Config) -> float | None:
    """Check a checkpoint against the kind and this eval; return its trained lambda.

    The lambda comes from the run's own resolved config, never a flag, so a
    frontier point cannot be labelled with the wrong one. The search budget must
    match too: it is the denominator of the cost term the policy was trained on.
    """
    spec = baseline(kind)
    if spec.requires_checkpoint and checkpoint is None:
        raise EvalError(
            f"{kind.value} evaluates a trained adapter: pass --checkpoint, the training "
            f"output directory that holds {RESOLVED_CONFIG_FILENAME}"
        )
    if not spec.requires_checkpoint:
        if checkpoint is not None:
            raise EvalError(f"{kind.value} runs the base model; it takes no --checkpoint")
        return None
    path = Path(str(checkpoint)) / RESOLVED_CONFIG_FILENAME
    try:
        trained = Config.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EvalError(f"no resolved config at {path}: {exc}") from exc
    if trained.env.search_budget != config.env.search_budget:
        raise EvalError(
            f"{path} trained with search_budget={trained.env.search_budget}, this eval "
            f"runs {config.env.search_budget}; the cost term was normalised by the former"
        )
    if trained.model.policy_repo != config.model.policy_repo:
        raise EvalError(
            f"{path} is an adapter for {trained.model.policy_repo}, not {config.model.policy_repo}"
        )
    trained_prompt = (trained.model.prompt_format, trained.model.system_prompt)
    if trained_prompt != (config.model.prompt_format, config.model.system_prompt):
        raise EvalError(
            f"{path} trained on {trained.model.prompt_format.value} prompts, this eval would "
            f"hand it {config.model.prompt_format.value} ones (or another system prompt); "
            "a policy is measured on the input it learned from"
        )
    return trained.reward.lambda_retrieval_cost if kind is BaselineKind.TRAINED else None


def _served_model(kind: BaselineKind, model: str | None, config: Config) -> str:
    """What to ask vLLM for: the base model, or the name an adapter is served under."""
    if baseline(kind).requires_checkpoint and model is None:
        raise EvalError(
            f"{kind.value} needs --model: the name its adapter is served under "
            f"(vllm serve --lora-modules NAME=CHECKPOINT/adapter)"
        )
    return model if model is not None else config.model.policy_repo


def _execute(  # pragma: no cover - needs vllm serve, the retrieval service and the scorer
    args: argparse.Namespace,
    kind: BaselineKind,
    config: Config,
    context: EvalContext,
    examples: Sequence[QAExample],
    episode: EpisodeConfig,
    model: str,
    trained_lambda: float | None,
) -> int:
    """Build the live policy, retriever and scorer, and run. Wiring only."""
    from verisearch.faithfulness.nli import (
        NliFaithfulnessScorer,
        NliSpec,
        TransformersNliScorer,
    )
    from verisearch.retrieval.client import HttpRetriever

    try:
        retriever = HttpRetriever(config.retrieval.service_url)
        check_serving(
            retriever.health(),
            context,
            ef_search=config.retrieval.ef_search,
            max_passage_chars=config.retrieval.max_passage_chars,
        )
        sampling = Sampling()
        policy = VllmHttpPolicy(args.policy_url, model, sampling=sampling)
        nli = NliSpec(
            model_name=config.faithfulness.nli_model,
            entailment_threshold=config.faithfulness.entailment_threshold,
            device=args.nli_device,
        )
        identity = RunIdentity(
            run_name=args.run_name,
            kind=kind,
            policy_model=model,
            checkpoint=args.checkpoint,
            trained_lambda=trained_lambda,
            sampling=sampling,
            retriever_fingerprint=context.retriever_fingerprint,
            ef_search=config.retrieval.ef_search,
            max_passage_chars=config.retrieval.max_passage_chars,
            config_fingerprint=config.fingerprint,
            nli_model=nli.model_name,
            workers=args.workers,
            started_at=now(),
        )
        run = run_and_write(
            runner_for(kind, policy, retriever, episode),
            examples,
            identity=identity,
            context=context,
            out_dir=Path(args.out_dir),
            scorer=NliFaithfulnessScorer(TransformersNliScorer(nli)),
            resamples=args.resamples,
            seed=args.seed,
        )
    except (*_EXPECTED, PolicyError) as exc:
        return _fail(str(exc))
    print(run.report.summary())
    print(f"\nwrote {args.out_dir}")
    return 0


def eval_context(args: argparse.Namespace) -> int:
    """`scripts/03_eval.sh`, first half. Resolve the context every run shares.

    **The keystone of section 8.** "All on identical eval sets with the identical
    retriever" is a promise until the retriever fingerprint is read from the
    index itself rather than typed on a command line. This command reads
    `meta.json`, pairs it with the eval set, and writes one `context.json` that
    every baseline run then loads.

    Written once, shared by all five runs. If it were derived per run, two runs
    could disagree about what they measured and still compare cleanly.
    """
    index_dir = Path(args.index)
    examples_path = Path(args.examples)
    out_path = Path(args.out)

    try:
        meta = load_meta(index_dir)
        examples = load_jsonl(examples_path)
        context = context_for(
            [example.question_id for example in examples],
            dataset=args.dataset,
            split=args.split,
            retriever_fingerprint=meta.retriever_fingerprint,
            k=args.k,
        )
    except _EXPECTED as exc:
        return _fail(str(exc))

    print(f"index       {index_dir} ({meta.index_type}, {meta.n_vectors} vectors)")
    print(f"embedder    {meta.embedder_model} fingerprint={meta.embedder_fingerprint}")
    print(f"corpus      fingerprint={meta.corpus_fingerprint}")
    print(f"eval set    {examples_path} ({context.n_examples} examples)")
    print(f"examples    fingerprint={context.examples_fingerprint}")
    print(f"k           {context.k}")

    if args.plan:
        print("\nplan only, nothing written.")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(context.model_dump_json(indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")
    print("every baseline run must load this file, not rebuild it")
    return 0


def eval_report(args: argparse.Namespace) -> int:
    """`scripts/03_eval.sh`, second half. Scored rows in, section 9 table out."""
    results_path = Path(args.results)
    context_path = Path(args.context)
    out_path = Path(args.out)

    try:
        context = EvalContext.model_validate_json(Path(context_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return _fail(f"{context_path} is not an eval context: {exc}")

    try:
        results = read_results(results_path)
        report = aggregate(
            results,
            run_name=args.run_name,
            kind=BaselineKind(args.kind),
            context=context,
            resamples=args.resamples,
            seed=args.seed,
        )
    except _EXPECTED as exc:
        return _fail(str(exc))

    print(report.summary())
    if args.plan:
        print("\nplan only, nothing written.")
        return 0

    write_report(report, out_path)
    print(f"\nwrote {out_path}")
    return 0


def eval_compare(args: argparse.Namespace) -> int:
    """Section 1's headline: paired deltas between two finished runs, and the claim.

    `compare_runs` over two `eval-run` directories, candidate minus reference.
    Both have to be on the same context (`check_comparable`), with rows for the
    same questions in the same order, or it refuses: a paired delta over
    mismatched rows compares each question with a different one and still
    prints a narrow interval.
    """
    reference_dir, candidate_dir = Path(args.reference), Path(args.candidate)
    try:
        reference = load_run(reference_dir / REPORT_JSON, reference_dir / RESULTS_JSONL)
        candidate = load_run(candidate_dir / REPORT_JSON, candidate_dir / RESULTS_JSONL)
        comparison = compare_runs(reference, candidate, resamples=args.resamples, seed=args.seed)
    except _EXPECTED as exc:
        return _fail(str(exc))

    print(comparison.summary())
    if args.out is None or args.plan:
        return 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(comparison.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


def sweep_points_command(args: argparse.Namespace) -> int:
    """`scripts/04_sweep.sh`: one line per point - run name, lambda, run directory.

    The script loops over these to train and evaluate each point. Printed by
    the same `sweep_points` the frontier reads, so a script cannot name a run
    differently from where the frontier looks for it.
    """
    try:
        spec = load_sweep(Path(args.manifest))
        points = sweep_points(spec, root=args.root)
    except _EXPECTED as exc:
        return _fail(str(exc))
    if args.configs:
        print(" ".join(str(path) for path in spec.base))
        return 0
    for point in points:
        value = point.config.reward.lambda_retrieval_cost
        print(f"{point.run_name}\t{value:g}\t{spec.output_dir / point.run_name}")
    return 0


def frontier(args: argparse.Namespace) -> int:
    """`scripts/04_sweep.sh`, final step. Manifest in, frontier table out.

    Refuses an incomplete sweep and a sweep whose points were measured
    differently, both inside `load_sweep_results`. Exit code 1 rather than 0
    when the diagnostics say there is no trade-off: a sweep that did not measure
    one is a result the script should not quietly pass on to a figure.
    """
    manifest_path = Path(args.manifest)

    try:
        spec = load_sweep(manifest_path)
        points, _ = load_sweep_results(spec, root=args.root)
    except _EXPECTED as exc:
        return _fail(str(exc))

    curve = pareto_frontier(points)
    diagnostics = diagnose(points)
    table = frontier_table(curve, diagnostics)
    print(table)

    if not args.plan:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(table + "\n", encoding="utf-8")
        print(f"\nwrote {out_path}")

        if args.figure is not None:
            # `no branch`: the false arm needs matplotlib, so CI can only ever
            # take the failure path. The test covers both arms conditionally on
            # whether the [plot] extra happens to be installed.
            figure_code = _write_figure(curve, args.figure, spec.name)
            if figure_code != 0:  # pragma: no branch
                return figure_code

    if not diagnostics.is_a_frontier:
        print(
            "\nnot writing this up as a frontier: the sweep did not measure a trade-off",
            file=sys.stderr,
        )
        return 1
    return 0


def _write_figure(curve: Frontier, path: str, title: str) -> int:
    """Draw the PNG. Needs the [plot] extra; the table is already on disk.

    A missing extra must not cost the numbers, so this is the last thing the
    command does and its failure is reported without discarding the table.
    """
    try:
        from verisearch.eval.frontier import save_frontier

        written = save_frontier(curve, path, title=title)
    except _EXPECTED as exc:
        return _fail(str(exc))
    print(f"wrote {written}")  # pragma: no cover - needs the [plot] extra
    return 0  # pragma: no cover - needs the [plot] extra


def regression_set_command(args: argparse.Namespace) -> int:
    """Write the fixed set `eval-regression` measures. Run once, then keep the file.

    The file is the contract, the way `context.json` is for an experiment: the
    reference and every nightly run are scored on exactly these questions. So it
    refuses to overwrite one that exists. Rewriting it - even deterministically,
    from a dev file that has since changed - makes the reference incomparable,
    and `eval-regression` would then refuse every night until a new reference
    is promoted.
    """
    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        return _fail(
            f"{out_path} already exists. It is the set the reference was scored on; "
            f"pass --force only alongside promoting a new reference."
        )
    try:
        examples = load_jsonl(Path(args.examples))
        chosen = regression_set(examples, args.n, seed=args.seed, split=Split(args.split))
    except _EXPECTED as exc:
        return _fail(str(exc))

    fingerprint = examples_fingerprint(example.question_id for example in chosen)
    print(f"source      {args.examples}")
    print(f"chosen      {len(chosen)} {args.split} examples, seed {args.seed}")
    print(f"examples    fingerprint={fingerprint}")
    if args.plan:
        print("\nplan only, nothing written.")
        return 0
    write_jsonl(chosen, out_path)
    print(f"\nwrote {out_path}")
    return 0


def eval_regression(args: argparse.Namespace) -> int:
    """`scripts/03_eval.sh --regression`. Section 10's nightly `eval-regression`.

    Exit 0 when F1 held or the drop is within noise, 1 when it regressed, 2 when
    the comparison could not be made at all. A comparison that cannot be made is
    never a pass: a missing reference, a reference from another set or another
    index, and candidate rows for the wrong questions all exit 2.

    The candidate's context is rebuilt here from the index's own `meta.json` and
    the regression set, rather than copied from the reference - otherwise
    `check_comparable` would be comparing the reference with itself.
    """
    reference_dir = Path(args.reference)
    try:
        examples = load_jsonl(Path(args.examples))
        if len(examples) != args.n:
            return _fail(
                f"{args.examples} holds {len(examples)} examples, not the {args.n} this gate "
                f"is defined on. Build it with `regression-set --n {args.n}`."
            )
        meta = load_meta(Path(args.index))
        context = context_for(
            [example.question_id for example in examples],
            dataset=args.dataset,
            split=args.split,
            retriever_fingerprint=meta.retriever_fingerprint,
            k=args.k,
        )
        reference = load_run(reference_dir / REPORT_JSON, reference_dir / RESULTS_JSONL)
        rows = read_results(Path(args.candidate))
        report = aggregate(
            rows,
            run_name=args.run_name,
            kind=reference.report.kind,
            context=context,
            resamples=args.resamples,
            seed=args.seed,
        )
        verdict = check_regression(
            reference,
            EvalRun(report=report, results=rows),
            max_drop=args.max_f1_drop / 100.0,
            resamples=args.resamples,
            seed=args.seed,
        )
    except _EXPECTED as exc:
        return _fail(str(exc))

    print(verdict.summary())
    if verdict.status is RegressionStatus.REGRESSED:
        print(
            f"\nREGRESSED: F1 fell {-verdict.f1_delta.point * 100:.1f} pts and the interval "
            f"excludes zero",
            file=sys.stderr,
        )
        return 1
    return 0


def serve_bench(args: argparse.Namespace) -> int:
    """`scripts/05_serve_bench.sh`. Section 9's serving row, at every configured level.

    Reads what it is measuring from the server's `/health` - policy, adapter,
    hardware - so the footer under the table cannot describe a machine other
    than the one that answered. `--plan` goes as far as that read and stops
    before any load is sent.

    Exits 1, after writing everything, when `BenchReport.problems` finds a
    reason the table is not section 9's: a failed request, a level that never
    reached its concurrency, or a p99 with too few requests behind it. Same
    convention as `frontier`: the numbers are kept, the exit code refuses them.
    """
    examples_path = Path(args.examples)
    try:
        config = load_config(*args.config)
        serve = config.serve
        url = args.url if args.url is not None else serve.url
        examples = load_jsonl(examples_path)
        client, server = HttpPolicyClient.connect(url, timeout=serve.request_timeout_s)
    except _EXPECTED as exc:
        return _fail(str(exc))

    adapter = server.adapter if server.adapter is not None else "none (base model)"
    per_level = serve.warmup_requests + serve.requests_per_level
    print(f"server      {url} (protocol {server.protocol_version})")
    print(f"policy      {server.policy}, adapter {adapter}")
    print(f"hardware    {server.hardware}")
    print(f"config      server {server.config_fingerprint}, this run {config.fingerprint}")
    print(f"levels      {', '.join(str(level) for level in serve.concurrency_levels)}")
    print(
        f"requests    {serve.requests_per_level} per level after {serve.warmup_requests} "
        f"warmup, {per_level * len(serve.concurrency_levels)} in all"
    )
    print(f"questions   {len(examples)} from {examples_path}")

    if args.plan:
        print("\nplan only, no load sent, nothing written.")
        return 0

    try:
        run = run_benchmark(
            client,
            server,
            [example.question for example in examples],
            levels=serve.concurrency_levels,
            requests_per_level=serve.requests_per_level,
            warmup=serve.warmup_requests,
            request_timeout_s=serve.request_timeout_s,
            batches=serve.throughput_batches,
            resamples=config.eval.bootstrap_resamples,
            confidence=config.eval.confidence_level,
            seed=config.seed,
        )
    except _EXPECTED as exc:
        return _fail(str(exc))

    table = run.report.table()
    print(f"\n{table}")
    report_path, requests_path = write_bench(run, args.out)
    table_path = Path(args.table)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(table + "\n", encoding="utf-8")
    print(f"\nwrote {report_path}\nwrote {requests_path}\nwrote {table_path}")

    problems = run.report.problems()
    for problem in problems:
        print(f"not section 9's table - {problem}", file=sys.stderr)
    return 1 if problems else 0


def _add_prepare_data(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "prepare-data", help="download the datasets, split them, and build the corpus"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(DATASET_SPECS),
        default=list(DATASET_SPECS),
        help="PROJECT.md section 7's four by default, in this order - the order decides "
        "which text wins when two datasets share a title",
    )
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--seed", type=int, default=42, help="split seed; configs/base.yaml seed")
    parser.add_argument(
        "--limit", type=int, default=None, help="rows per HF split, for a smoke build only"
    )
    parser.add_argument("--force", action="store_true", help="overwrite a finished build")
    parser.set_defaults(handler=prepare_data)


def _add_build_index(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("build-index", help="embed a corpus and build a vector index")
    parser.add_argument("--corpus", required=True, help="corpus JSONL from build_corpus")
    parser.add_argument("--out", required=True, help="directory to write the index into")
    _add_embedder_args(parser)
    parser.add_argument("--index-type", choices=("brute", "hnsw"), default="hnsw")
    parser.add_argument("--hnsw-m", type=int, default=DEFAULT_HNSW_M)
    parser.add_argument("--ef-construction", type=int, default=DEFAULT_EF_CONSTRUCTION)
    parser.add_argument("--ef-search", type=int, default=DEFAULT_EF_SEARCH)
    parser.add_argument(
        "--force", action="store_true", help="overwrite an index that is already there"
    )
    parser.set_defaults(handler=build_index)


def _add_embedder_args(parser: argparse.ArgumentParser) -> None:
    """The flags `EmbedderSpec` is built from. Shared, so the index and the
    service that serves it cannot default differently."""
    parser.add_argument("--model", default=DEFAULT_EMBEDDER_MODEL)
    parser.add_argument("--dim", type=int, default=DEFAULT_EMBEDDER_DIM)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--query-instruction",
        default=None,
        help="BGE query prefix. Default off - BAAI report v1.5 works without it, "
        "and it is untested here. Measure both before trusting either.",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="store raw vectors. Inner product then stops equalling cosine.",
    )


def _add_serve_retrieval(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "serve-retrieval", help="serve a built index at retrieval.service_url"
    )
    parser.add_argument("--index", required=True, help="index directory from build-index")
    parser.add_argument("--corpus", required=True, help="the corpus JSONL the index was built on")
    parser.add_argument(
        "--config",
        nargs="+",
        default=[str(DEFAULT_CONFIG_PATH)],
        help="config YAML files, merged left to right; the address is retrieval.service_url",
    )
    _add_embedder_args(parser)
    parser.set_defaults(handler=serve_retrieval)


def _add_eval_context(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "eval-context", help="resolve the shared context every baseline run must use"
    )
    parser.add_argument("--index", required=True, help="index directory, read for its fingerprint")
    parser.add_argument("--examples", required=True, help="eval set JSONL")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--out", default=CONTEXT_FILENAME)
    parser.set_defaults(handler=eval_context)


def _add_retrieval_check(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "retrieval-check", help="measure a built index: HNSW recall, query instruction, pages"
    )
    parser.add_argument("--index", required=True, help="index directory from build-index")
    parser.add_argument("--corpus", required=True, help="the corpus JSONL the index was built on")
    parser.add_argument("--examples", required=True, help="questions with gold pages, e.g. dev")
    parser.add_argument("--n", type=int, default=1000, help="questions to sample")
    parser.add_argument("--k", type=int, default=3, help="results per search; retrieval.top_k")
    parser.add_argument("--ef", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="results/tables/retrieval_checks.json")
    parser.add_argument(
        "--config",
        nargs="+",
        default=[str(DEFAULT_CONFIG_PATH)],
        help="config YAML files; the configured efSearch is retrieval.ef_search",
    )
    _add_embedder_args(parser)
    parser.set_defaults(handler=retrieval_check)


def _add_train_sample(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "train-sample", help="write the questions GRPO trains on as an eval set"
    )
    parser.add_argument("--questions", nargs="+", required=True, help="training JSONL files")
    parser.add_argument("--per-file", type=int, required=True, help="questions drawn per file")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--config", nargs="+", default=[str(DEFAULT_CONFIG_PATH)], help="for the seed"
    )
    parser.set_defaults(handler=train_sample)


def _add_serve_policy(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "serve-policy", help="vllm serve the base model and every trained adapter"
    )
    parser.add_argument("--checkpoints", default="checkpoints", help="training output dirs")
    parser.add_argument("--port", type=int, default=8001, help="eval-run's --policy-url port")
    parser.add_argument("--gpu-memory", type=float, default=0.6, help="vLLM's share of the GPU")
    parser.add_argument(
        "--config", nargs="+", default=[str(DEFAULT_CONFIG_PATH)], help="config YAML files"
    )
    parser.set_defaults(handler=serve_policy)


def _add_serve_api(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "serve-api", help="serve whole episodes at serve.url: what serve-bench measures"
    )
    parser.add_argument("--policy-url", default=DEFAULT_POLICY_URL, help="vllm serve's address")
    parser.add_argument("--model", default=None, help="an adapter's served name; default base")
    parser.add_argument("--checkpoint", default=None, help="that adapter's training output dir")
    parser.add_argument(
        "--config", nargs="+", default=[str(DEFAULT_CONFIG_PATH)], help="config YAML files"
    )
    parser.set_defaults(handler=serve_api)


def _add_eval_run(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "eval-run", help="run one system over an eval set and write its run directory"
    )
    parser.add_argument("--kind", choices=tuple(kind.value for kind in BaselineKind), required=True)
    parser.add_argument("--examples", required=True, help="the eval set JSONL")
    parser.add_argument("--context", required=True, help="context.json from eval-context")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--out-dir", required=True, help="the run directory to write")
    parser.add_argument(
        "--config",
        nargs="+",
        default=[str(DEFAULT_CONFIG_PATH)],
        help="config YAML files, merged left to right",
    )
    parser.add_argument("--policy-url", default=DEFAULT_POLICY_URL, help="vllm serve's address")
    parser.add_argument("--model", default=None, help="served name; default model.policy_repo")
    parser.add_argument(
        "--checkpoint", default=None, help="training output directory, for sft_only and trained"
    )
    parser.add_argument("--workers", type=int, default=16, help="episodes run at once")
    parser.add_argument("--nli-device", default="cuda", help="where the faithfulness scorer runs")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(handler=eval_run)


def _add_eval_report(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("eval-report", help="aggregate scored rows into a report")
    parser.add_argument("--results", required=True, help="results JSONL from the harness")
    parser.add_argument("--context", required=True, help="context.json from eval-context")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--kind", choices=tuple(kind.value for kind in BaselineKind), required=True)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="report.json")
    parser.set_defaults(handler=eval_report)


def _add_eval_compare(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "eval-compare", help="paired deltas between two eval-run directories, and the claim"
    )
    parser.add_argument("--reference", required=True, help="eval-run directory compared against")
    parser.add_argument("--candidate", required=True, help="eval-run directory under test")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", help="also write the comparison as JSON here")
    parser.set_defaults(handler=eval_compare)


def _add_sweep_points(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "sweep-points", help="list a sweep's points: run name, lambda, run directory"
    )
    parser.add_argument("--manifest", required=True, help="sweep manifest YAML")
    parser.add_argument("--root", default=None, help="resolves the manifest's relative paths")
    parser.add_argument(
        "--configs", action="store_true", help="print the base config files instead"
    )
    parser.set_defaults(handler=sweep_points_command)


def _add_frontier(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("frontier", help="build the accuracy vs retrieval frontier")
    parser.add_argument("--manifest", required=True, help="sweep manifest YAML")
    parser.add_argument("--root", default=None, help="resolves the manifest's relative paths")
    parser.add_argument("--out", default="results/frontier.md")
    parser.add_argument("--figure", default=None, help="also write a PNG; needs the [plot] extra")
    parser.set_defaults(handler=frontier)


def _add_regression_set(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "regression-set", help="write the fixed example set the nightly regression gate uses"
    )
    parser.add_argument("--examples", required=True, help="processed examples JSONL, splits set")
    parser.add_argument("--n", type=int, default=100, help="section 10: 100")
    parser.add_argument("--split", choices=tuple(split.value for split in Split), default="dev")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/regression/examples.jsonl")
    parser.add_argument("--force", action="store_true", help="overwrite an existing set")
    parser.set_defaults(handler=regression_set_command)


def _add_eval_regression(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "eval-regression", help="compare tonight's run with the reference on the fixed set"
    )
    parser.add_argument("--examples", required=True, help="the set from regression-set")
    parser.add_argument("--index", required=True, help="index directory, read for its fingerprint")
    parser.add_argument(
        "--reference", required=True, help="directory holding report.json and results.jsonl"
    )
    parser.add_argument("--candidate", required=True, help="tonight's results JSONL on the set")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--n", type=int, default=100, help="the size the gate is defined on")
    parser.add_argument(
        "--max-f1-drop", type=float, default=2.0, help="in F1 points; section 10 says 2"
    )
    parser.add_argument("--run-name", default="nightly")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.set_defaults(handler=eval_regression)


def _add_serve_bench(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser(
        "serve-bench", help="load-benchmark the policy server at every configured concurrency"
    )
    parser.add_argument(
        "--examples", required=True, help="eval set JSONL; its questions are the load"
    )
    parser.add_argument(
        "--config",
        nargs="+",
        default=[str(DEFAULT_CONFIG_PATH)],
        help="config YAML files, merged left to right; levels and counts come from serve:",
    )
    parser.add_argument("--url", default=None, help="policy server; default serve.url")
    parser.add_argument(
        "--out", default="results/raw/serve", help="directory for bench.json and requests.jsonl"
    )
    parser.add_argument("--table", default="results/tables/serving.md")
    parser.set_defaults(handler=serve_bench)


_DESCRIPTION = """Entry points for the scripts in scripts/. The decisions live here rather
than in bash because mypy, ruff and pytest reach this package and do not reach
a shell script. Pass --plan before the subcommand to resolve and print what
would happen without writing anything."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m verisearch.cli", description=_DESCRIPTION)
    parser.add_argument(
        "--plan",
        action="store_true",
        help="resolve and print what would happen, write nothing",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_prepare_data(subparsers)
    _add_build_index(subparsers)
    _add_serve_retrieval(subparsers)
    _add_retrieval_check(subparsers)
    _add_eval_context(subparsers)
    _add_eval_run(subparsers)
    _add_train_sample(subparsers)
    _add_serve_policy(subparsers)
    _add_serve_api(subparsers)
    _add_eval_report(subparsers)
    _add_eval_compare(subparsers)
    _add_sweep_points(subparsers)
    _add_frontier(subparsers)
    _add_regression_set(subparsers)
    _add_eval_regression(subparsers)
    _add_serve_bench(subparsers)
    return parser


def _force_utf8() -> None:
    """Print UTF-8 regardless of the console's codepage.

    A Windows console defaults to cp1252, and Python then writes stderr with
    `backslashreplace` - so the frontier table's lambda column arrives as a
    literal `\u03bb`. The numbers are still right and the output is unreadable.

    Guarded by an isinstance check rather than a try/except: under pytest,
    `sys.stdout` is a capture object with no `reconfigure`.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch. Returns an exit code and never raises `SystemExit` itself.

    `--plan` is global and comes before the subcommand, so every command can be
    driven to the point just before it writes anything. That is what makes the
    shell scripts auditable: `01_build_index.sh --plan` prints the fingerprint
    the index will carry without spending an hour embedding a corpus.
    """
    _force_utf8()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = args.handler
    result: int = handler(args)
    return result


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())

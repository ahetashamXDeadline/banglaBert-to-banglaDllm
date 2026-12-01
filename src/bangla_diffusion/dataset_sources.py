from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Any, Iterable, Iterator

from .phase2_config import ResolvedPhase2Config


@dataclass
class RawDocument:
    source: str
    source_subset: str | None
    original_id: str | None
    original_url: str | None
    publisher: str | None
    category: str | None
    date: str | None
    text: str
    headline: str | None
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _hf_token(config: ResolvedPhase2Config, required: bool = True) -> str | None:
    name = str(config.values.get("hf_token_env", "HF_TOKEN"))
    value = os.environ.get(name)
    if required and not value:
        raise RuntimeError(
            f"Environment variable {name} is missing. CulturaX and the primary "
            "news corpus are gated. Accept their access terms and set the token in "
            f"PowerShell with: $env:{name} = 'hf_...'"
        )
    return value


def _load_dataset(*args, **kwargs):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError("Install the project's datasets dependency first") from error
    return load_dataset(*args, **kwargs)


def _stream_shuffle(dataset, seed: int, buffer_size: int):
    if hasattr(dataset, "shuffle") and buffer_size > 1:
        return dataset.shuffle(seed=seed, buffer_size=buffer_size)
    return dataset


def inspect_source_schemas(config: ResolvedPhase2Config, sample_rows: int = 2000) -> dict:
    token = _hf_token(config, required=True)
    report: dict[str, Any] = {}
    datasets = config.section("datasets")

    cultura = datasets["culturax"]
    culture_ds = _load_dataset(
        cultura["dataset"],
        cultura.get("config"),
        split=cultura.get("split", "train"),
        streaming=True,
        token=token,
    )
    first = next(iter(culture_ds))
    report["culturax"] = {
        "columns": list(first),
        "feature_schema": str(getattr(culture_ds, "features", None)),
        "sample": {key: str(value)[:200] for key, value in first.items()},
    }

    news = datasets["news"]
    primary_ds = _load_dataset(
        news["primary_dataset"],
        news.get("primary_config"),
        split=news.get("primary_split", "train"),
        streaming=True,
        token=token,
    )
    primary_ds = _stream_shuffle(
        primary_ds, int(news["shuffle_seed"]), min(int(news["shuffle_buffer"]), 10000)
    )
    labels: set[str] = set()
    primary_first = None
    for index, row in enumerate(primary_ds):
        primary_first = primary_first or row
        if row.get("source") is not None:
            labels.add(str(row["source"]))
        if index + 1 >= sample_rows:
            break
    report["news_primary"] = {
        "columns": list(primary_first or {}),
        "feature_schema": str(getattr(primary_ds, "features", None)),
        "sampled_source_labels": sorted(labels),
        "sample": {key: str(value)[:200] for key, value in (primary_first or {}).items()},
    }

    fallback_ds = _load_dataset(
        news["fallback_dataset"],
        news.get("fallback_config"),
        split=news.get("fallback_splits", ["train"])[0],
        streaming=True,
    )
    fallback_first = next(iter(fallback_ds))
    report["news_fallback"] = {
        "columns": list(fallback_first),
        "feature_schema": str(getattr(fallback_ds, "features", None)),
        "sample": {key: str(value)[:200] for key, value in fallback_first.items()},
    }

    nctb = datasets["nctb"]
    nctb_ds = _load_dataset(
        nctb["dataset"],
        nctb.get("config"),
        split=nctb.get("split", "train"),
        streaming=True,
    )
    nctb_first = next(iter(nctb_ds))
    report["nctb"] = {
        "columns": list(nctb_first),
        "feature_schema": str(getattr(nctb_ds, "features", None)),
        "sample": {key: str(value)[:200] for key, value in nctb_first.items()},
    }
    return report


def iter_culturax(config: ResolvedPhase2Config) -> Iterator[RawDocument]:
    settings = config.section("datasets")["culturax"]
    token = _hf_token(config, required=True)
    dataset = _load_dataset(
        settings["dataset"],
        settings.get("config"),
        split=settings.get("split", "train"),
        streaming=True,
        token=token,
    )
    dataset = _stream_shuffle(
        dataset, int(settings["shuffle_seed"]), int(settings["shuffle_buffer"])
    )
    for index, row in enumerate(dataset):
        if "text" not in row:
            raise KeyError(f"CulturaX schema has no 'text' field: {list(row)}")
        yield RawDocument(
            source="culturax",
            source_subset="bn",
            original_id=str(row.get("id") or row.get("url") or index),
            original_url=_nullable(row.get("url")),
            publisher=None,
            category=None,
            date=_nullable(row.get("timestamp")),
            text=str(row["text"]),
            headline=None,
            metadata={key: value for key, value in row.items() if key != "text"},
        )


def _nullable(value: Any) -> str | None:
    if value is None:
        return None
    rendered = str(value).strip()
    return rendered or None


def _meta_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {"raw_meta": value}
        except json.JSONDecodeError:
            return {"raw_meta": value}
    return {}


def iter_news_primary(config: ResolvedPhase2Config) -> Iterator[RawDocument]:
    settings = config.section("datasets")["news"]
    token = _hf_token(config, required=True)
    dataset = _load_dataset(
        settings["primary_dataset"],
        settings.get("primary_config"),
        split=settings.get("primary_split", "train"),
        streaming=True,
        token=token,
    )
    dataset = _stream_shuffle(
        dataset, int(settings["shuffle_seed"]), int(settings["shuffle_buffer"])
    )
    required_label = str(settings["required_source_label"])
    seen_schema = False
    for index, row in enumerate(dataset):
        if not seen_schema:
            required = {"text", "source"}
            missing = required - set(row)
            if missing:
                raise KeyError(
                    f"Primary news schema is missing {sorted(missing)}; columns={list(row)}"
                )
            seen_schema = True
        if str(row.get("source")) != required_label:
            continue
        meta = _meta_dict(row.get("meta"))
        text = str(row.get("text") or "")
        headline = _nullable(meta.get("headline") or meta.get("title"))
        yield RawDocument(
            source="news",
            source_subset=required_label,
            original_id=_nullable(meta.get("article_id") or meta.get("id")) or str(index),
            original_url=_nullable(meta.get("url")),
            publisher=_nullable(meta.get("publisher") or meta.get("newspaper")),
            category=_nullable(meta.get("category") or meta.get("section")),
            date=_nullable(meta.get("date") or meta.get("published_date")),
            text=text,
            headline=headline,
            metadata=meta,
        )


def iter_news_fallback(config: ResolvedPhase2Config) -> Iterator[RawDocument]:
    settings = config.section("datasets")["news"]
    for split in settings.get("fallback_splits", ["train"]):
        dataset = _load_dataset(
            settings["fallback_dataset"],
            settings.get("fallback_config"),
            split=split,
            streaming=True,
        )
        dataset = _stream_shuffle(
            dataset,
            int(settings["shuffle_seed"]) + sum(ord(char) for char in split),
            int(settings["shuffle_buffer"]),
        )
        for index, row in enumerate(dataset):
            if "content" not in row:
                raise KeyError(
                    f"Fallback news schema has no content field; columns={list(row)}"
                )
            title = _nullable(row.get("title"))
            content = str(row.get("content") or "")
            yield RawDocument(
                source="news",
                source_subset=f"fallback:{split}",
                original_id=_nullable(row.get("__index_level_0__")) or f"{split}-{index}",
                original_url=_nullable(row.get("url")),
                publisher="prothom_alo",
                category=_nullable(row.get("category_bn") or row.get("category")),
                date=_nullable(row.get("published_date")),
                text=content,
                headline=title,
                metadata={
                    "author": _nullable(row.get("author")),
                    "modification_date": _nullable(row.get("modification_date")),
                    "tag": _nullable(row.get("tag")),
                    "source_split": split,
                },
            )


def iter_nctb(config: ResolvedPhase2Config) -> Iterator[RawDocument]:
    settings = config.section("datasets")["nctb"]
    dataset = _load_dataset(
        settings["dataset"],
        settings.get("config"),
        split=settings.get("split", "train"),
        streaming=True,
    )
    dataset = _stream_shuffle(
        dataset, int(settings["shuffle_seed"]), int(settings["shuffle_buffer"])
    )
    for index, row in enumerate(dataset):
        if "text" not in row:
            raise KeyError(f"NCTB schema has no 'text' field: {list(row)}")
        metadata = {key: value for key, value in row.items() if key != "text"}
        yield RawDocument(
            source="nctb",
            source_subset="Bangla-TextBook",
            original_id=_nullable(
                row.get("id") or row.get("book_id") or row.get("chapter_id")
            )
            or str(index),
            original_url=None,
            publisher="NCTB",
            category=_nullable(row.get("subject") or row.get("class")),
            date=None,
            text=str(row["text"]),
            headline=_nullable(row.get("chapter") or row.get("title")),
            metadata=metadata,
        )


def iter_source(config: ResolvedPhase2Config, source: str) -> Iterable[RawDocument]:
    if source == "culturax":
        return iter_culturax(config)
    if source == "news":
        adapter = str(config.section("datasets")["news"].get("adapter", "primary"))
        if adapter == "primary":
            return iter_news_primary(config)
        if adapter == "fallback":
            return iter_news_fallback(config)
        raise ValueError("news.adapter must be 'primary' or 'fallback'")
    if source == "nctb":
        return iter_nctb(config)
    raise ValueError(f"Unknown source: {source}")

"""Load the policy files and expose a LangChain retriever (BM25, no embeddings needed)."""
import re
from pathlib import Path
from typing import Any, List

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents.base import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import MarkdownHeaderTextSplitter
from pydantic import ConfigDict
from rank_bm25 import BM25Okapi

from config import DATA_DIR

STOPWORDS = set(
    "a an and are as at be by can could do does for from how i if in is it its me my of on or "
    "please should so that the their then there this to us was we what when where which who will "
    "with would you your".split()
)
# Words that appear in many questions but say nothing about the policy topic.
GENERIC_WORDS = {"campus", "student", "helpdesk", "policy", "use", "get", "need", "want", "help"}


class PolicyRetriever(BaseRetriever):
    """BM25 retriever that drops chunks sharing no topical word with the query.
    An empty result means "nothing relevant", which the graph turns into an abstain.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    chunks: List[Document]
    bm25: Any
    k: int = 4
    min_score: float = 0.5


def stem_word(word: str) -> str:
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word

def tokenize(text: str) -> List[str]:
    text = text.lower().replace("wi-fi", "wifi")
    return [stem_word(word) for word in re.findall(r"[a-z0-9]+", text) if word not in STOPWORDS]

def parse_policy_file(path: Path, splitter: MarkdownHeaderTextSplitter) -> List[Document]:
    raw = path.read_text(encoding="utf-8")
    match = re.search(r"Policy ID:\s*(P\d+)\s*-\s*(.+)", raw)
    if not match:
        raise ValueError(f"{path.name} has no 'Policy ID: Pn - Title' header")
    policy_id, title = match.group(1), match.group(2).strip()
    chunks: List[Document] = []
    for section in splitter.split_text(raw):
        section_title = section.metadata.get("section")
        if not section_title:  # intro text before the first '##' has no facts
            continue
        chunks.append(
            Document(
                page_content=f"[{policy_id} {title}] {section_title}\n{section.page_content.strip()}",
                metadata={"source": policy_id, "title": title, "file": path.name},
            )
        )
    return chunks

def load_policy_chunks() -> List[Document]:
    """Read data/*.md, split by section, and keep the policy ID as chunk metadata."""
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("##", "section")])
    policy_files: List[Path] = sorted(Path(DATA_DIR).glob("*.md"))
    chunks: List[Document] = []
    for path in policy_files:
        chunks.extend(parse_policy_file(path, splitter))
    return chunks

def _get_relevant_documents(
    self: PolicyRetriever,
    query: str,
    *,
    run_manager: CallbackManagerForRetrieverRun | None = None,
) -> List[Document]:
    generic = {stem_word(word) for word in GENERIC_WORDS}
    tokens = [t for t in tokenize(query) if t not in generic]
    if not tokens:
        return []
    scores = self.bm25.get_scores(tokens)
    ranked = sorted(zip(scores, self.chunks), key=lambda pair: pair[0], reverse=True)
    return [
        Document(page_content=doc.page_content, metadata={**doc.metadata, "score": float(score)})
        for score, doc in ranked[: self.k]
        if score > self.min_score
    ]

PolicyRetriever._get_relevant_documents = _get_relevant_documents
PolicyRetriever.__abstractmethods__ = frozenset()

def build_retriever(k: int = 4) -> PolicyRetriever:
    chunks = load_policy_chunks()
    bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])
    return PolicyRetriever(chunks=chunks, bm25=bm25, k=k)

def format_passages(docs: List[Document]) -> str:
    return "\n\n".join(d.page_content for d in docs)

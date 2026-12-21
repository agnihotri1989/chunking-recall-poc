from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from chunking_recall_poc.chunkers import fixed_chunk, hierarchical_chunk, semantic_chunk
from chunking_recall_poc.cloud_store import QdrantChunkStore, embed_texts

console = Console()

SAMPLE_POLICY_DOC = """
## 1. UPI Instant Refund Policy
Standard failed UPI merchant payments are automatically refunded to your linked bank account within 24 hours.
You can track the live UTR status directly inside the BharatPay mobile app under Order History.
However, if the disputed transaction exceeds ₹25,000, manual fraud verification is mandatory and the refund takes 3 to 5 business days.

## 2. Wallet KYC & Cashback Rules
Minimum KYC wallets have a strict monthly loading limit of ₹10,000 as per RBI guidelines.
Upgrading to Full Video KYC unlocks a ₹1,00,000 wallet balance limit and zero-fee bank transfers.
Diwali promotional cashback vouchers expire automatically after 15 days if left unused.

## 3. International Card Charges
Using your BharatPay debit card for foreign currency transactions attracts a 3.5% forex markup fee.
An additional 18% GST applies strictly on the forex markup component, not on the total purchase amount.
"""


def run_poc() -> None:
    console.print("\n[bold cyan]1. Running all 3 Chunking Strategies...[/bold cyan]")

    fixed_chunks = fixed_chunk(SAMPLE_POLICY_DOC, chunk_size=180)
    semantic_chunks = semantic_chunk(
        SAMPLE_POLICY_DOC,
        embed_fn=lambda sents: embed_texts(sents, task_type="SEMANTIC_SIMILARITY"),
        similarity_threshold=0.76,
    )
    parents, hier_children = hierarchical_chunk(SAMPLE_POLICY_DOC)

    summary = Table(title="Chunking Breakdown")
    summary.add_column("Strategy", style="bold")
    summary.add_column("Chunks Indexed in Qdrant Cloud")
    summary.add_row("Fixed-Size (180 chars)", str(len(fixed_chunks)))
    summary.add_row("Semantic (Topic-Shift)", str(len(semantic_chunks)))
    summary.add_row("Hierarchical (Parent -> Child)", f"{len(hier_children)} children -> {len(parents)} parents")
    console.print(summary)

    console.print("\n[bold cyan]2. Indexing all chunks into Qdrant Cloud...[/bold cyan]")
    store = QdrantChunkStore()
    store.index_chunks(fixed_chunks + semantic_chunks + hier_children)
    console.print("[bold green]✔ Cloud indexing complete![/bold green]\n")

    # Tricky Query: Exception clause par hai (₹40,000 > ₹25,000)
    query = "Mera ₹40,000 ka UPI payment fail ho gaya, refund kitne din mein aayega?"
    console.print(f"[bold yellow]User Query:[/bold yellow] {query}\n")

    for strategy in ("fixed", "semantic", "hierarchical"):
        hit = store.search(query, strategy=strategy, top_k=1)[0]
        body = (
            f"[bold]Vector Score:[/bold] {hit.score}\n"
            f"[bold]Matched Chunk:[/bold] {hit.matched_text}\n"
        )
        if strategy == "hierarchical":
            body += f"\n[bold green]Returned Parent Context (Sent to LLM):[/bold green]\n{hit.returned_context}"

        border = "red" if strategy == "fixed" else "green"
        console.print(Panel(body, title=f"Strategy: {strategy.upper()}", border_style=border))


if __name__ == "__main__":
    run_poc()
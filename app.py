"""
Gradio interface for contract comparison.

Simple two-file upload interface for comparing contracts using LegalBERT embeddings.
"""
import gradio as gr
from pathlib import Path

from src.comparator.core import ContractComparator
from src.parsers import parse_pdf_from_bytes, parse_docx_from_bytes

# Initialize comparator (loads LegalBERT model)
print("Loading Contract Comparator...")
comparator = ContractComparator(llm_model="llama3.1:8b")
print("Ready!")


def parse_document(file_path: str) -> list[str]:
    """
    Parse a document (PDF or DOCX) into clauses.

    Args:
        file_path: Path to the uploaded file

    Returns:
        List of clauses
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    # Read file bytes
    with open(file_path, 'rb') as f:
        file_bytes = f.read()

    if suffix == '.pdf':
        return parse_pdf_from_bytes(file_bytes)
    elif suffix in ['.docx', '.doc']:
        return parse_docx_from_bytes(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def compare_contracts(
    original_file,
    revised_file,
    max_explanations: int = 10,
    explain_threshold: float = 0.90,
    max_recommendations: int = 5
):
    """
    Compare two contract documents and return results.

    Args:
        original_file: Original contract file (PDF or DOCX)
        revised_file: Revised contract file (PDF or DOCX)
        max_explanations: Maximum number of LLM explanations to generate
        explain_threshold: Similarity threshold for generating explanations
        max_recommendations: Maximum number of LLM recommendations to generate

    Returns:
        Formatted results string
    """
    if original_file is None or revised_file is None:
        return "Please upload both original and revised contracts."

    try:
        # Parse documents
        print(f"Parsing original file: {original_file}")
        original_clauses = parse_document(original_file)
        print(f"Found {len(original_clauses)} clauses in original")

        print(f"Parsing revised file: {revised_file}")
        revised_clauses = parse_document(revised_file)
        print(f"Found {len(revised_clauses)} clauses in revised")

        # Compare
        results = comparator.compare_clauses(
            original_clauses,
            revised_clauses,
            explain_threshold=explain_threshold,
            max_explanations=max_explanations,
            max_recommendations=max_recommendations
        )

        # Format output
        output = []
        output.append("=" * 80)
        output.append("CONTRACT COMPARISON RESULTS")
        output.append("=" * 80)
        output.append("")

        # Summary
        summary = results["summary"]
        output.append("SUMMARY")
        output.append("-" * 80)
        output.append(f"Original clauses: {summary['total_clauses_a']}")
        output.append(f"Revised clauses: {summary['total_clauses_b']}")
        output.append(f"Total changes: {summary['changed_clauses']}")
        output.append(f"Change rate: {summary['change_rate']}")
        output.append("")

        # Change breakdown
        type_counts = {"deleted": 0, "added": 0, "modified": 0}
        for c in results["changes"]:
            type_counts[c["type"]] += 1

        output.append("CHANGE BREAKDOWN")
        output.append("-" * 80)
        output.append(f"Deleted clauses: {type_counts['deleted']}")
        output.append(f"Added clauses: {type_counts['added']}")
        output.append(f"Modified clauses: {type_counts['modified']}")
        output.append("")

        # Detailed changes
        output.append("DETAILED CHANGES")
        output.append("-" * 80)
        output.append("")

        for i, change in enumerate(results["changes"][:20], 1):  # Limit to first 20 for display
            change_type = change["type"].upper()
            clause_a_num = change.get("clause_num_a", "-")
            clause_b_num = change.get("clause_num_b", "-")
            similarity = change.get("similarity", 0.0)

            output.append(f"Change #{i}: {change_type}")
            output.append(f"Original clause #: {clause_a_num}")
            output.append(f"Revised clause #: {clause_b_num}")
            output.append(f"Similarity: {similarity:.2%}")
            output.append("")

            # Show clause text (truncated)
            if change_type != "DELETED":
                clause_text = change.get("clause_b", "")[:200]
                output.append(f"Revised text: {clause_text}...")
            else:
                clause_text = change.get("clause_a", "")[:200]
                output.append(f"Original text: {clause_text}...")

            output.append("")
            output.append("-" * 40)
            output.append("")

        # Explanations
        if results["explanations"]:
            output.append("")
            output.append("LLM EXPLANATIONS")
            output.append("-" * 80)
            output.append("")

            for i, exp in enumerate(results["explanations"], 1):
                output.append(f"Explanation #{i} ({exp['type'].upper()})")
                output.append(f"Clause: Original #{exp.get('clause_num_a', '-')} → Revised #{exp.get('clause_num_b', '-')}")
                output.append(f"Similarity: {exp.get('similarity', 0.0):.2%}")
                output.append("")
                output.append(exp["explanation"])
                output.append("")
                output.append("-" * 40)
                output.append("")

        # Recommendations
        if results.get("recommendations"):
            output.append("")
            output.append("RECOMMENDED CLAUSES")
            output.append("-" * 80)
            output.append("")

            for i, rec in enumerate(results["recommendations"], 1):
                output.append(f"Recommendation #{i} ({rec['change_type'].upper()})")
                output.append(f"Clause: Original #{rec.get('clause_num_a', '-')} → Revised #{rec.get('clause_num_b', '-')}")
                output.append(f"Similarity: {rec.get('similarity', 0.0):.2%}")
                output.append("")

                # Show original and revised (truncated)
                if rec['change_type'] != "added":
                    output.append(f"Original: {rec['clause_a'][:150]}...")
                if rec['change_type'] != "deleted":
                    output.append(f"Revised: {rec['clause_b'][:150]}...")

                output.append("")
                output.append("Recommended:")
                output.append(rec["recommended"])
                output.append("")
                output.append("-" * 40)
                output.append("")

        return "\n".join(output)

    except Exception as e:
        import traceback
        error_details = traceback.format_exc()
        return f"Error during comparison:\n\n{str(e)}\n\nDetails:\n{error_details}"


# Create Gradio interface
with gr.Blocks(title="Contract Comparison") as demo:
    gr.Markdown("# Contract Comparison Tool")
    gr.Markdown("Upload two contracts (PDF or DOCX) to compare them using LegalBERT semantic analysis.")

    with gr.Row():
        with gr.Column():
            original_file = gr.File(
                label="Original Contract",
                file_types=[".pdf", ".docx", ".doc"]
            )
        with gr.Column():
            revised_file = gr.File(
                label="Revised Contract",
                file_types=[".pdf", ".docx", ".doc"]
            )

    with gr.Row():
        max_explanations = gr.Slider(
            minimum=0,
            maximum=20,
            value=10,
            step=1,
            label="Max LLM Explanations (0 = no limit)"
        )
        explain_threshold = gr.Slider(
            minimum=0.5,
            maximum=1.0,
            value=0.90,
            step=0.05,
            label="Explanation Threshold"
        )
        max_recommendations = gr.Slider(
            minimum=0,
            maximum=10,
            value=5,
            step=1,
            label="Max Recommendations (0 = none)"
        )

    compare_btn = gr.Button("Compare Contracts", variant="primary")

    output = gr.Textbox(
        label="Comparison Results",
        lines=30,
        max_lines=50,
        show_copy_button=True
    )

    compare_btn.click(
        fn=compare_contracts,
        inputs=[original_file, revised_file, max_explanations, explain_threshold, max_recommendations],
        outputs=output
    )

    gr.Markdown("""
    ## How it works

    1. **Upload two contracts** in PDF or DOCX format
    2. **Adjust settings** for LLM explanations (optional)
    3. **Click "Compare Contracts"** to analyze

    The tool will:
    - Extract clauses from both documents
    - Use LegalBERT embeddings to find semantic similarities
    - Match clauses using optimal assignment matching
    - Identify added, deleted, and modified clauses
    - Generate natural language explanations for significant changes

    ## Notes

    - Requires Ollama running locally with llama3.1:8b model
    - Processing time depends on document size (typically 1-3 minutes)
    - LLM explanations are cached to improve performance
    """)


if __name__ == "__main__":
    try:
        demo.launch(server_name="0.0.0.0", server_port=7860)
    except KeyboardInterrupt:
        print("\nShutting down gracefully...")
    except Exception as e:
        print(f"\nError: {e}")
        raise

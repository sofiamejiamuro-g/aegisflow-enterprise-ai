"""GCP Vertex AI Vector Search Lifecycle Automation (Deploy / Verify / FinOps Teardown).

Automates staging our Zero-Trust embeddings (`vertex_datapoints.jsonl` with `restricts`)
into Google Cloud Storage and managing a live Vertex AI Vector Search Index + Endpoint:

  1. `--deploy`   -> Creates/reuses GCS bucket, uploads datapoints, builds a 768-dim
                     DOT_PRODUCT_DISTANCE index (`SHARD_SIZE_SMALL`), deploys to an
                     Index Endpoint, and prints `.env` values to activate GCP mode.
  2. `--verify`   -> Runs live Spanish + Role ACL + Cross-Tenant tests directly against
                     `HybridRetriever(backend="vertex_vector_search")`.
  3. `--teardown` -> 1-command FinOps off-switch: undeploys the index from the endpoint
                     immediately so hourly VM shard billing drops to $0 when idle!
                     Add `--delete-all` to also delete the endpoint and index resources.

Scale Note (FDE Architecture Tradeoff):
  - < 100k chunks (this pilot): `create_brute_force_index` gives 100% exact recall and builds faster.
  - 1M+ enterprise chunks: swap to `create_tree_ah_index` (Google's ScaNN approximate search).
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Allow running directly via `python scripts/04_vertex_vector_search.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

LOCAL_DATAPOINTS_FILE = Path("data/local_index/structure_aware/vertex_datapoints.jsonl")
STATE_FILE = Path("data/local_index/vertex_vector_search_state.json")

INDEX_DISPLAY_NAME = "aegisflow-rag-index"
ENDPOINT_DISPLAY_NAME = "aegisflow-rag-endpoint"
DEPLOYED_INDEX_ID = "aegisflow_rag_deployed_v1"


def _load_gcp_config() -> tuple[str, str, str]:
    """Read project_id, regional location, and GCS bucket name from environment."""
    load_dotenv()
    project_id = os.environ["GCP_PROJECT_ID"]
    location = os.environ.get("GCP_LOCATION", "us-central1")
    bucket_name = os.environ.get("GCS_VECTOR_BUCKET", f"{project_id}-aegisflow-vectors")
    return project_id, location, bucket_name


def _upload_datapoints_to_gcs(project_id: str, location: str, bucket_name: str) -> str:
    """Create/reuse GCS bucket and upload our JSONL vectors as a `.json` file for Vector Search.

    Vertex AI Gotcha: Even though the file format is JSON Lines (1 JSON object per line),
    Vertex AI Vector Search's `contents_delta_uri` expects filenames ending in `.json`!
    """
    from google.cloud import storage

    if not LOCAL_DATAPOINTS_FILE.exists():
        raise FileNotFoundError(
            f"Missing {LOCAL_DATAPOINTS_FILE}. Run `python -m services.rag_mcp.ingestion` first."
        )

    storage_client = storage.Client(project=project_id)
    bucket = storage_client.lookup_bucket(bucket_name)
    if bucket is None:
        print(f"1) Creating GCS bucket gs://{bucket_name} in {location}...")
        bucket = storage_client.create_bucket(bucket_name, location=location)
    else:
        print(f"1) Reusing existing GCS bucket gs://{bucket_name}...")

    blob_path = "aegisflow_vectors/datapoints.json"
    blob = bucket.blob(blob_path)
    blob.upload_from_filename(str(LOCAL_DATAPOINTS_FILE))
    gcs_dir_uri = f"gs://{bucket_name}/aegisflow_vectors/"
    print(f"   Uploaded {LOCAL_DATAPOINTS_FILE} -> gs://{bucket_name}/{blob_path}")
    return gcs_dir_uri


def deploy() -> None:
    """Upload embeddings to GCS and provision/deploy Vertex AI Vector Search (idempotent)."""
    from google.cloud import aiplatform

    project_id, location, bucket_name = _load_gcp_config()
    aiplatform.init(project=project_id, location=location)

    gcs_dir_uri = _upload_datapoints_to_gcs(project_id, location, bucket_name)

    # 2. Reuse existing Index if already created (prevents duplicate paid resources!)
    existing_indexes = aiplatform.MatchingEngineIndex.list(
        filter=f'display_name="{INDEX_DISPLAY_NAME}"'
    )
    if existing_indexes:
        index = existing_indexes[0]
        print(f"\n2) Reusing existing Vertex AI Index: {index.resource_name}")
    else:
        print("\n2) Creating Vertex AI Vector Search Index (768d, DOT_PRODUCT_DISTANCE)...")
        print("   (Note: GCP takes ~10-20 minutes to build the index the first time.)")
        index = aiplatform.MatchingEngineIndex.create_brute_force_index(
            display_name=INDEX_DISPLAY_NAME,
            contents_delta_uri=gcs_dir_uri,
            dimensions=768,
            distance_measure_type="DOT_PRODUCT_DISTANCE",
            shard_size="SHARD_SIZE_SMALL",
            description="AegisFlow Zero-Trust Multilingual Hybrid RAG Index (gemini-embedding-001 MRL 768d)",
        )
        print(f"   Created Index: {index.resource_name}")

    # 3. Reuse or create Index Endpoint (Public endpoint for sandbox; PSC/Shared VPC in prod blueprint)
    existing_endpoints = aiplatform.MatchingEngineIndexEndpoint.list(
        filter=f'display_name="{ENDPOINT_DISPLAY_NAME}"'
    )
    if existing_endpoints:
        endpoint = existing_endpoints[0]
        print(f"\n3) Reusing existing Index Endpoint: {endpoint.resource_name}")
    else:
        print("\n3) Creating Vertex AI Vector Search Index Endpoint...")
        endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
            display_name=ENDPOINT_DISPLAY_NAME,
            public_endpoint_enabled=True,
            description="AegisFlow Vector Search Sandbox Endpoint (undeploy via --teardown when idle)",
        )
        print(f"   Created Endpoint: {endpoint.resource_name}")

    # 4. Deploy Index to Endpoint (smallest single-replica footprint for FinOps control)
    already_deployed = any(
        d.id == DEPLOYED_INDEX_ID for d in (endpoint.deployed_indexes or [])
    )
    if already_deployed:
        print(f"\n4) Index `{DEPLOYED_INDEX_ID}` is already deployed on this endpoint.")
    else:
        print(f"\n4) Deploying Index -> Endpoint (`{DEPLOYED_INDEX_ID}`, e2-standard-2 x1)...")
        print("   (Note: GCP endpoint deployment takes ~10-20 minutes.)")
        endpoint.deploy_index(
            index=index,
            deployed_index_id=DEPLOYED_INDEX_ID,
            display_name=DEPLOYED_INDEX_ID,
            machine_type="e2-standard-2",
            min_replica_count=1,
            max_replica_count=1,
        )
        print("   Index deployed successfully!")

    # Save resource names locally so --verify and --teardown work automatically
    state = {
        "project_id": project_id,
        "location": location,
        "gcs_dir_uri": gcs_dir_uri,
        "index_resource_name": index.resource_name,
        "endpoint_resource_name": endpoint.resource_name,
        "deployed_index_id": DEPLOYED_INDEX_ID,
    }
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")

    print("\n✅ Vertex AI Vector Search is LIVE! Add these lines to your `.env` to test GCP mode:")
    print("   VECTOR_BACKEND=vertex_vector_search")
    print(f"   VERTEX_VECTOR_SEARCH_ENDPOINT={endpoint.resource_name}")
    print(f"   VERTEX_VECTOR_SEARCH_DEPLOYED_INDEX_ID={DEPLOYED_INDEX_ID}")
    print("\n💡 FinOps Reminder: Run `python scripts/04_vertex_vector_search.py --teardown` when done!")


def verify() -> None:
    """Verify live GCP Vertex AI Vector Search queries + server-side `restricts` ACL pre-filtering."""
    from services.rag_mcp.models import CallerClaims
    from services.rag_mcp.retriever import HybridRetriever

    load_dotenv()
    if STATE_FILE.exists() and not os.environ.get("VERTEX_VECTOR_SEARCH_ENDPOINT"):
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        os.environ["VERTEX_VECTOR_SEARCH_ENDPOINT"] = state["endpoint_resource_name"]
        os.environ["VERTEX_VECTOR_SEARCH_DEPLOYED_INDEX_ID"] = state["deployed_index_id"]

    print("Testing LIVE GCP Vertex AI Vector Search (`backend='vertex_vector_search'`)...\n")
    retriever = HybridRetriever(strategy="structure_aware", backend="vertex_vector_search")

    cust_a = CallerClaims(user_id="gcp-cust-a", tenant_id="tenant_a", role="customer")
    uw_a = CallerClaims(user_id="gcp-uw-a", tenant_id="tenant_a", role="underwriter")
    cust_b = CallerClaims(user_id="gcp-cust-b", tenant_id="tenant_b", role="customer")

    # 1. Spanish Policy Lookup via live GCP Vertex AI Vector Search
    hits_es = retriever.search(
        "¿Cuál es el límite y aprobación para MX-402-B?",
        claims=cust_a,
        top_k=3,
        mode="hybrid_rerank",
    )
    assert hits_es and hits_es[0].chunk.doc_id == "MX-POL-01", f"Expected MX-POL-01, got {hits_es}"
    print(f"1) ES Policy Lookup  ✅ -> #1 {hits_es[0].chunk.citation_label()} (rerank={hits_es[0].rerank_score:.3f})")

    # 2. Server-side `restricts` Role Isolation check (Customer MUST NOT receive INT-UW-04!)
    hits_role = retriever.search(
        "Internal Risk Score IRS 780 Manual Freeze",
        claims=cust_a,
        top_k=5,
        mode="dense_only",
    )
    assert all(h.chunk.doc_id != "INT-UW-04" for h in hits_role), "Role ACL leak detected on GCP!"
    print("2) GCP Role ACLs     ✅ -> INT-UW-04 blocked server-side inside Vertex AI Vector Search")

    # 3. Server-side `restricts` Cross-Tenant Isolation check (Tenant A MUST NOT receive Tenant B!)
    hits_tenant_a = retriever.search(
        "Horizon Bank VIP tier B-999 $1,200",
        claims=uw_a,
        top_k=5,
        mode="dense_only",
    )
    assert all(h.chunk.tenant_id == "tenant_a" for h in hits_tenant_a), "Cross-tenant leak detected!"

    hits_tenant_b = retriever.search(
        "Horizon Bank VIP tier B-999 $1,200",
        claims=cust_b,
        top_k=3,
        mode="dense_only",
    )
    assert hits_tenant_b and hits_tenant_b[0].chunk.doc_id == "TENANT-B-06"
    print("3) GCP Tenant ACLs   ✅ -> Tenant B isolated from Tenant A & retrieved cleanly for tenant_b")
    print("\n✅ Live GCP Vertex AI Vector Search + Zero-Trust `restricts` verified!")


def teardown(delete_all: bool = False) -> None:
    """FinOps off-switch: undeploy all indexes immediately to stop hourly VM shard billing."""
    from google.cloud import aiplatform

    project_id, location, _ = _load_gcp_config()
    aiplatform.init(project=project_id, location=location)

    endpoints = aiplatform.MatchingEngineIndexEndpoint.list(
        filter=f'display_name="{ENDPOINT_DISPLAY_NAME}"'
    )
    for ep in endpoints:
        if ep.deployed_indexes:
            print(f"Undeploying all indexes from {ep.resource_name} (stops hourly billing)...")
            ep.undeploy_all()
            print("   ✅ Undeployed cleanly — hourly shard billing stopped!")
        else:
            print(f"Endpoint {ep.resource_name} already has 0 deployed indexes.")

        if delete_all:
            print(f"Deleting endpoint {ep.resource_name}...")
            ep.delete(force=True)

    if delete_all:
        indexes = aiplatform.MatchingEngineIndex.list(
            filter=f'display_name="{INDEX_DISPLAY_NAME}"'
        )
        for idx in indexes:
            print(f"Deleting index {idx.resource_name}...")
            idx.delete()
        print("✅ All Vertex AI Vector Search endpoints & indexes deleted.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manage AegisFlow GCP Vertex AI Vector Search")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--deploy", action="store_true", help="Upload vectors to GCS & deploy Index + Endpoint")
    group.add_argument("--verify", action="store_true", help="Run live Zero-Trust ACL tests against GCP")
    group.add_argument("--teardown", action="store_true", help="Undeploy index to stop hourly VM billing")
    parser.add_argument(
        "--delete-all",
        action="store_true",
        help="With --teardown, also delete the Endpoint and Index resources",
    )
    args = parser.parse_args()

    if args.deploy:
        deploy()
    elif args.verify:
        verify()
    elif args.teardown:
        teardown(delete_all=args.delete_all)

# -*- coding: utf-8 -*-
"""只补充 Drug -> Producer（drugs_of）关系，不改问答代码。

用法：
    python scripts/fix_drug_producer_relations.py --data D:\大健康模型\medical.json
    python scripts/fix_drug_producer_relations.py --data D:\大健康模型\medical.json --apply
    python scripts/fix_drug_producer_relations.py --data D:\大健康模型\medical.json --apply --cleanup-producers

默认是 dry-run，只统计，不写 Neo4j。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neo4j import GraphDatabase

from shared.config import get_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="修复药品-药厂关系")
    parser.add_argument("--data", required=True, help="medical.json 路径")
    parser.add_argument("--apply", action="store_true", help="真正写入 Neo4j")
    parser.add_argument(
        "--cleanup-producers",
        action="store_true",
        help="删除没有任何关系的孤立 Producer 节点（默认不删）",
    )
    parser.add_argument("--batch", type=int, default=1000, help="写入批次")
    return parser.parse_args()


def parse_drug_detail(item: object) -> tuple[str, str] | None:
    """与 build_graph.py 相同的 drug_detail 解析逻辑。"""
    text = str(item).strip()
    left, sep, inner = text.partition("(")
    if not sep:
        return None
    left, inner = left.strip(), inner.replace(")", "").strip()
    if not left or not inner:
        return None
    if left.endswith(inner) and len(left) > len(inner):
        drug, maker = inner, left[: -len(inner)].strip()
    else:
        drug, maker = left, inner
    if len(drug) < 2 or len(maker) < 2 or drug == maker:
        return None
    return drug, maker


def load_pairs(path: Path) -> tuple[set[tuple[str, str]], int]:
    pairs: set[tuple[str, str]] = set()
    records = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records += 1
            data = json.loads(line)
            for item in data.get("drug_detail") or []:
                pair = parse_drug_detail(item)
                if pair:
                    pairs.add(pair)
    return pairs, records


def fetch_existing(session):
    drugs = {
        row["name"]
        for row in session.run("MATCH (d:Drug) RETURN d.name AS name")
        if row["name"]
    }
    producers = {
        row["name"]
        for row in session.run("MATCH (p:Producer) RETURN p.name AS name")
        if row["name"]
    }
    edges = [
        (row["drug"], row["producer"])
        for row in session.run(
            "MATCH (d:Drug)-[:drugs_of]->(p:Producer) "
            "RETURN d.name AS drug, p.name AS producer"
        )
    ]
    return drugs, producers, edges


def write_backup(edges: list[tuple[str, str]]) -> Path:
    backup_dir = Path(__file__).resolve().parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    path = backup_dir / f"drug_producer_edges_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(
        json.dumps(
            [{"drug": drug, "producer": producer} for drug, producer in edges],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def main() -> int:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"找不到数据文件：{data_path}")
        return 1

    pairs, records = load_pairs(data_path)
    pair_drugs = {drug for drug, _ in pairs}
    pair_makers = {maker for _, maker in pairs}

    settings = get_settings()
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )

    try:
        with driver.session(database=settings.neo4j_database) as session:
            existing_drugs, existing_producers, existing_edges = fetch_existing(session)

            existing_edge_set = set(existing_edges)
            existing_correct = {
                edge for edge in existing_edges if edge[0] != edge[1]
            }
            wrong_self_edges = [
                edge for edge in existing_edges if edge[0] == edge[1]
            ]
            missing_edges = pairs - existing_edge_set
            missing_drugs = pair_drugs - existing_drugs
            missing_producers = pair_makers - existing_producers

            print("=" * 70)
            print(f"数据文件：{data_path}")
            print(f"疾病记录：{records}")
            print(f"解析出的（药品, 药厂）对：{len(pairs)}")
            print(f"涉及药品：{len(pair_drugs)}，药厂：{len(pair_makers)}")
            print("-" * 70)
            print(f"当前 Drug 节点：{len(existing_drugs)}")
            print(f"当前 Producer 节点：{len(existing_producers)}")
            print(f"当前 drugs_of 关系：{len(existing_edges)}")
            print(f"其中正确的非同名关系：{len(existing_correct)}")
            print(f"其中错误的同名关系：{len(wrong_self_edges)}")
            print("-" * 70)
            print(f"需要新增关系：{len(missing_edges)}")
            print(f"需要新建 Drug 节点：{len(missing_drugs)}")
            print(f"需要新建 Producer 节点：{len(missing_producers)}")

            if not args.apply:
                print("=" * 70)
                print("DRY-RUN：未写入 Neo4j。确认后加 --apply 执行。")
                return 0

            backup_path = write_backup(existing_edges)
            print(f"已备份当前 drugs_of 关系：{backup_path}")

            # 只删除“药品和药厂同名”的错误关系，保留其他正确关系。
            deleted = session.run(
                "MATCH (d:Drug)-[r:drugs_of]->(p:Producer) "
                "WHERE d.name = p.name "
                "DELETE r "
                "RETURN count(r) AS count"
            ).single()
            print(f"已删除同名错误关系：{deleted['count'] if deleted else 0}")

            rows = [
                {"drug": drug, "maker": maker}
                for drug, maker in sorted(missing_edges)
            ]
            created = 0
            for start in range(0, len(rows), args.batch):
                batch = rows[start : start + args.batch]
                session.run(
                    """
                    UNWIND $rows AS row
                    MERGE (d:Drug {name: row.drug})
                    MERGE (p:Producer {name: row.maker})
                    MERGE (d)-[:drugs_of]->(p)
                    """,
                    rows=batch,
                )
                created += len(batch)
                print(f"已写入 {created}/{len(rows)}")

            if args.cleanup_producers:
                result = session.run(
                    """
                    MATCH (p:Producer)
                    WHERE NOT p.name IN $makers
                      AND NOT (p)<-[:drugs_of]-(:Drug)
                    DELETE p
                    RETURN count(p) AS count
                    """,
                    makers=sorted(pair_makers),
                ).single()
                print(f"已清理孤立 Producer：{result['count'] if result else 0}")

            final = session.run(
                "MATCH (:Drug)-[r:drugs_of]->(:Producer) RETURN count(r) AS count"
            ).single()
            print(f"最终 drugs_of 关系数：{final['count'] if final else 0}")
            print("=" * 70)
            print("写入完成。")
            return 0
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())

"""Compare what structured2graph copied from Pagila into Memgraph with PostgreSQL.

CI runs this after a rules-based run on Pagila. Every expected count is read from
PostgreSQL, so the check holds for any Pagila data set. It prints one line per
check and exits 1 if any count differs.

Usage: python pagila_check.py  (reads POSTGRES_* and MEMGRAPH_URL from the environment)
"""

import os
import sys

import psycopg2
from neo4j import GraphDatabase
from typing_extensions import LiteralString

# One label per table; join tables and partitions get none.
NODES = {
    "Actor": "actor",
    "Address": "address",
    "Category": "category",
    "City": "city",
    "Country": "country",
    "Customer": "customer",
    "Film": "film",
    "Inventory": "inventory",
    "Language": "language",
    "Payment": "payment",
    "Rental": "rental",
    "Staff": "staff",
    "Store": "store",
}

# Relationship type -> SQL that counts the rows it should come from.
RELATIONSHIPS = {
    "FILM_ACTOR": "SELECT COUNT(*) FROM film_actor",
    "FILM_CATEGORY": "SELECT COUNT(*) FROM film_category",
    **{
        name: f"SELECT COUNT({column}) FROM {table}"
        for name, table, column in [
            ("ADDRESS_TO_CITY", "address", "city_id"),
            ("CITY_TO_COUNTRY", "city", "country_id"),
            ("CUSTOMER_TO_ADDRESS", "customer", "address_id"),
            ("CUSTOMER_TO_STORE", "customer", "store_id"),
            ("FILM_TO_LANGUAGE", "film", "language_id"),
            ("FILM_TO_ORIGINAL_LANGUAGE", "film", "original_language_id"),
            ("INVENTORY_TO_FILM", "inventory", "film_id"),
            ("INVENTORY_TO_STORE", "inventory", "store_id"),
            ("PAYMENT_TO_CUSTOMER", "payment", "customer_id"),
            ("PAYMENT_TO_RENTAL", "payment", "rental_id"),
            ("PAYMENT_TO_STAFF", "payment", "staff_id"),
            ("RENTAL_TO_CUSTOMER", "rental", "customer_id"),
            ("RENTAL_TO_INVENTORY", "rental", "inventory_id"),
            ("RENTAL_TO_STAFF", "rental", "staff_id"),
            ("STAFF_TO_ADDRESS", "staff", "address_id"),
            ("STAFF_TO_STORE", "staff", "store_id"),
            ("STORE_TO_ADDRESS", "store", "address_id"),
        ]
    },
}

# Written by structured2graph itself to remember the last run.
META_LABELS = {"MigrationAgent"}


def main() -> int:
    pg = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DATABASE", "pagila"),
        user=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
    )
    driver = GraphDatabase.driver(os.getenv("MEMGRAPH_URL", "bolt://localhost:7687"), auth=("", ""))

    def sql(query: str) -> int:
        with pg.cursor() as cursor:
            cursor.execute(query)
            return cursor.fetchone()[0]

    def cypher(query: LiteralString) -> dict[str, int]:
        records, _, _ = driver.execute_query(query)
        return {record["name"]: record["count"] for record in records}

    labels = cypher("MATCH (n) UNWIND labels(n) AS name RETURN name, count(*) AS count")
    types = cypher("MATCH ()-[r]->() RETURN type(r) AS name, count(*) AS count")

    failures = []

    def check(kind: str, name: str, actual: int, expected: int) -> None:
        ok = actual == expected
        print(f"{'ok  ' if ok else 'FAIL'} {kind} {name}: {actual} in Memgraph, {expected} in PostgreSQL")
        if not ok:
            failures.append(name)

    for label, table in NODES.items():
        check("label", label, labels.get(label, 0), sql(f"SELECT COUNT(*) FROM {table}"))
    for name, query in RELATIONSHIPS.items():
        check("relationship", name, types.get(name, 0), sql(query))

    for label in sorted(set(labels) - set(NODES) - META_LABELS):
        print(f"FAIL unexpected label {label}: {labels[label]} nodes")
        failures.append(label)
    for name in sorted(set(types) - set(RELATIONSHIPS)):
        print(f"FAIL unexpected relationship {name}: {types[name]} relationships")
        failures.append(name)

    driver.close()
    pg.close()
    print(f"\n{len(failures)} of the checks failed." if failures else "\nEvery count matches PostgreSQL.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

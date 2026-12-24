from pathlib import Path

import great_expectations as gx
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "sales_dataset.yaml"


def main():
    # 1. Charger la configuration du dataset
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    raw_path = ROOT / config["source"]["path"]
    df = pd.read_excel(raw_path)

    schema = config["schema"]
    expectations = []

    # 2. Vérifier la structure du tableau
    expectations.append(
        gx.expectations.ExpectTableColumnsToMatchSet(
            column_set=schema["required_columns"],
            exact_match=True,
        )
    )

    expectations.append(
        gx.expectations.ExpectTableRowCountToBeBetween(
            min_value=1
        )
    )

    # 3. Vérifier les valeurs non nulles
    for column in schema.get("not_null_columns", []):
        expectations.append(
            gx.expectations.ExpectColumnValuesToNotBeNull(
                column=column
            )
        )

    # 4. Vérifier les types déclarés dans le YAML
    type_mapping = {
        "string": ["str"],
        "integer": ["int64", "int32", "int"],
        "number": ["float64", "float32", "float", "int64", "int"],
        "datetime": ["datetime64[ns]"],
        "boolean": ["bool"],
    }

    for column, declared_type in schema.get("column_types", {}).items():
        if declared_type not in type_mapping:
            raise ValueError(
                f"Type non pris en charge dans le YAML : "
                f"{column} = {declared_type}"
            )

        expectations.append(
            gx.expectations.ExpectColumnValuesToBeInTypeList(
                column=column,
                type_list=type_mapping[declared_type],
            )
        )

    # 5. Vérifier l'unicité des identifiants
    for column in schema.get("unique_columns", []):
        expectations.append(
            gx.expectations.ExpectColumnValuesToBeUnique(
                column=column
            )
        )

    # 6. Vérifier les limites numériques
    for column, limits in schema.get("numeric_constraints", {}).items():
        expectations.append(
            gx.expectations.ExpectColumnValuesToBeBetween(
                column=column,
                min_value=limits.get("min"),
                max_value=limits.get("max"),
            )
        )

    # 7. Enregistrer les valeurs de référence des catégories
    for column in schema.get("allowed_values_columns", []):
        if column not in df.columns:
            raise ValueError(
                f"Colonne catégorielle absente du dataset : {column}"
            )

        allowed_values = sorted(
            df[column].dropna().astype(str).unique().tolist()
        )

        expectations.append(
            gx.expectations.ExpectColumnValuesToBeInSet(
                column=column,
                value_set=allowed_values,
            )
        )

    # 8. Créer et enregistrer la suite GX
    context = gx.get_context(
        mode="file",
        project_root_dir=str(ROOT),
    )

    suite = gx.ExpectationSuite(
        name="sales_contract",
        expectations=expectations,
    )

    context.suites.add_or_update(suite)

    print("SUITE GREAT EXPECTATIONS CREEE AVEC SUCCES")
    print(f"Dataset : {raw_path.name}")
    print(f"Nombre de lignes : {len(df)}")
    print(f"Nombre de colonnes : {len(df.columns)}")
    print(f"Nombre d'attentes : {len(expectations)}")
    print("Suite : sales_contract")


if __name__ == "__main__":
    main()

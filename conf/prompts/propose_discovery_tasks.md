# Analysis and Work Description
Analyze the given dataset and identify columns for UNION, JOIN and JOIN-CORRELATION discovery operations over a data lake. 

{query_dataset_description}

### Task Instructions:

1. **UNION TASKS** (union_tasks):
   - Identify groups of columns that could be combined with similar columns from other datasets.
   - Look for columns with similar names, types, or semantic meaning.
   - Format each entry in this way: {{"columns": ["col1", "col2", "col3", "col4"]}}.
   - Focus on WIDE set of columns, **even all the columns**; do not propose union-discovery tasks on few columns.

2. **JOIN TASKS** (join_tasks):
   - Identify columns that could serve as join keys: columns whose VALUES other datasets plausibly share (identifiers, codes, names of the same real-world entities — not merely unique values).
   - A column that only numbers this dataset's rows or records (a row number, a record id) is NOT a join key: another dataset's numbers would match it by coincidence.
   - Format each entry in this way: {{"columns": ["id_col1", "id_col2"]}}.
   - Ignore columns with very few unique values (like <5); focus on columns or group of columns that are **likely to be keys**.

3. **JOIN-CORRELATION TASKS** (join_correlation_tasks):
   - Identify pairs where one column is a join key and another correlates with it.
   - The join column follows the JOIN TASKS rules above.
   - Each entry: {{"join_column": "id_col", "correlation_column": "metric_col"}}.
   - Examples: user_id with total_purchases, product_id with price.
   - The correlation column MUST be numeric (e.g., amount, price, quantity, score, balance).
     Do not consider categorical columns (e.g. with boolean "yes/no", with categoricals "small/medium/large", ...).

### Notes

- Propose AT MOST 3 tasks for each task type.

### Critical Rules:

1. Your response must be a single JSON object (not an array).
2. The object must have exactly these 3 fields: "union_tasks", "join_tasks", "join_correlation_tasks".
3. Each field is an ARRAY of objects.
4. DO NOT include a "task" field in any object.
5. DO NOT wrap your response in an array.
6. Column names must exactly match those in the dataset.

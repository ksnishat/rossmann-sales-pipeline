{#
  Use a layer's custom schema as-is (staging, marts) instead of dbt's default
  "<target>_<custom>" concatenation, and fall back to the target schema for
  models without one. The ML model must land in the target schema because
  train_model.py reads an unqualified `train_cleaned`.
#}
{% macro generate_schema_name(custom_schema_name, node) -%}
    {%- if custom_schema_name is none -%}
        {{ target.schema }}
    {%- else -%}
        {{ custom_schema_name | trim }}
    {%- endif -%}
{%- endmacro %}

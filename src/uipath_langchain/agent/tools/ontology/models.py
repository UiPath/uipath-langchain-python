"""Inputs of the ontology tools, as the model reads them."""

from pydantic import BaseModel, Field


class OntologyQueryInput(BaseModel):
    """Input schema for natural language questions about an ontology."""

    user_query: str = Field(
        ...,
        description=(
            "Natural language question about the ontology's business objects. "
            "The tool will translate this to SQL, execute, and return an answer."
        ),
    )


class OntologyExecuteSqlInput(BaseModel):
    """Input schema for SQL statements over an ontology's business objects."""

    sql_query: str = Field(
        ...,
        description=(
            "Complete SQL SELECT statement. "
            "Use exact object and property names from the ontology definition."
        ),
    )

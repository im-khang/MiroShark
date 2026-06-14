"""
Ontology generation service
Interface 1: Analyze text content to generate entity and relationship type definitions suitable for social simulation
"""

import logging
import os
import queue
import threading
from typing import Dict, Any, List, Optional
from ..prompts import get_prompt
from ..utils.i18n import get_active_locale
from ..utils.llm_client import LLMClient, create_smart_llm_client


logger = logging.getLogger('miroshark.ontology')


class OntologyGenerator:
    """
    Ontology Generator
    Analyzes text content to generate entity and relationship type definitions
    """

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client or create_smart_llm_client()

    def generate(
        self,
        document_texts: List[str],
        simulation_requirement: str,
        additional_context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Generate ontology definition

        Args:
            document_texts: List of document texts
            simulation_requirement: Simulation requirement description
            additional_context: Additional context

        Returns:
            Ontology definition (entity_types, edge_types, etc.)
        """
        locale = get_active_locale()

        # Build user message
        user_message = self._build_user_message(
            document_texts,
            simulation_requirement,
            additional_context,
            locale=locale,
        )

        messages = [
            {"role": "system", "content": get_prompt("ontology.system", locale)},
            {"role": "user", "content": user_message}
        ]

        # Call LLM. Ontology schema is small; 2048 output tokens is enough.
        # Larger caps make local/router-backed reasoning models stall for minutes.
        llm_timeout = float(os.environ.get('ONTOLOGY_LLM_TIMEOUT_SECONDS', '60'))
        result_queue: queue.Queue = queue.Queue()
        def _call() -> None:
            try:
                result_queue.put(self.llm_client.chat_json(
                    messages=messages,
                    temperature=0.3,
                    max_tokens=2048,
                ))
            except Exception as exc:
                result_queue.put(exc)
        t = threading.Thread(target=_call, daemon=True)
        t.start()
        try:
            result = result_queue.get(timeout=llm_timeout)
        except queue.Empty:
            logger.warning(
                "Ontology LLM timed out after %.1fs; using deterministic fallback",
                llm_timeout,
            )
            result = self._fallback_ontology(document_texts, simulation_requirement)
        if isinstance(result, Exception):
            logger.warning("Ontology LLM call failed: %s; using deterministic fallback", result)
            result = self._fallback_ontology(document_texts, simulation_requirement)

        # Validate and post-process
        result = self._validate_and_process(result)

        return result

    @staticmethod
    def _fallback_ontology(document_texts: List[str], simulation_requirement: str) -> Dict[str, Any]:
        """Deterministic fallback when the LLM times out or fails.

        Generates a minimal but usable ontology from obvious entities in the
        prompt so the pipeline can continue instead of stalling.
        """
        combined = " ".join(document_texts).lower()
        entity_types: List[Dict[str, Any]] = []

        def _add(name: str, description: str, examples: List[str]) -> None:
            entity_types.append({
                "name": name,
                "description": description,
                "attributes": [
                    {"name": "name", "type": "text", "description": f"Name of the {name.lower()}"},
                ],
                "examples": examples,
            })

        _add("Person", "An individual person relevant to the scenario.", [])
        _add("Organization", "An organization or institution relevant to the scenario.", [])

        keywords_entities = {
            "university": ("University", "A university or academic institution.", ["university", "college", "school"]),
            "student": ("Student", "A student at an educational institution.", ["student", "alumni"]),
            "government": ("Government", "A government body or official.", ["government", "agency", "official"]),
            "company": ("Company", "A company or business entity.", ["company", "startup", "firm"]),
            "media": ("Media", "A media outlet or journalist.", ["media", "journalist", "reporter"]),
        }
        added_names = {e["name"] for e in entity_types}
        for keyword, (name, desc, exs) in keywords_entities.items():
            if keyword in combined and name not in added_names:
                _add(name, desc, exs)

        edge_types = [
            {
                "name": "MENTIONS",
                "description": "Entity is mentioned or discussed in relation to another.",
                "attributes": [],
                "source_targets": [
                    {"source": src, "target": tgt}
                    for src in ["Person", "Organization"]
                    for tgt in ["Person", "Organization"]
                    if src in added_names or src in {e["name"] for e in entity_types}
                    if tgt in added_names or tgt in {e["name"] for e in entity_types}
                    if src != tgt
                ],
            }
        ]

        return {
            "entity_types": entity_types,
            "edge_types": [e for e in edge_types if e["source_targets"]],
            "analysis_summary": (
                f"Deterministic fallback ontology for: {simulation_requirement[:120]}"
            ),
        }

    # Maximum text length sent to LLM (20,000 characters)
    # Most signal is in the first portion; reducing from 50K cuts inference
    # tokens by ~60% with negligible quality loss for ontology design.
    MAX_TEXT_LENGTH_FOR_LLM = 20000

    def _build_user_message(
        self,
        document_texts: List[str],
        simulation_requirement: str,
        additional_context: Optional[str],
        locale: str = "en",
    ) -> str:
        """Build user message"""

        # Merge texts
        combined_text = "\n\n---\n\n".join(document_texts)
        original_length = len(combined_text)

        # If text exceeds the limit, truncate (only affects content sent to LLM, does not affect graph building)
        if len(combined_text) > self.MAX_TEXT_LENGTH_FOR_LLM:
            combined_text = combined_text[:self.MAX_TEXT_LENGTH_FOR_LLM]
            combined_text += get_prompt(
                "ontology.user_truncation_note",
                locale,
                original_length=original_length,
                max_length=self.MAX_TEXT_LENGTH_FOR_LLM,
            )

        message = get_prompt(
            "ontology.user_intro",
            locale,
            simulation_requirement=simulation_requirement,
            combined_text=combined_text,
        )

        if additional_context:
            message += get_prompt(
                "ontology.user_additional_context",
                locale,
                additional_context=additional_context,
            )

        message += get_prompt("ontology.user_outro", locale)

        return message

    @staticmethod
    def _is_clean_identifier(s: str) -> bool:
        """Check that a type name is ASCII PascalCase or UPPER_SNAKE_CASE."""
        import re
        return bool(s) and bool(re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', s))

    def _validate_and_process(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and post-process results"""

        # Ensure required fields exist
        if "entity_types" not in result:
            result["entity_types"] = []
        if "edge_types" not in result:
            result["edge_types"] = []
        if "analysis_summary" not in result:
            result["analysis_summary"] = ""

        # Validate entity types — reject entries with non-ASCII / garbage names
        result["entity_types"] = [
            e for e in result["entity_types"]
            if isinstance(e, dict) and self._is_clean_identifier(e.get("name", ""))
        ]

        for entity in result["entity_types"]:
            if "attributes" not in entity:
                entity["attributes"] = []
            if "examples" not in entity:
                entity["examples"] = []
            # Ensure description does not exceed 100 characters
            if len(entity.get("description", "")) > 100:
                entity["description"] = entity["description"][:97] + "..."

        # Collect valid entity type names for relation target validation
        valid_type_names = {e["name"] for e in result["entity_types"]}

        # Validate relationship types
        for edge in result.get("edge_types", []):
            if "source_targets" not in edge:
                edge["source_targets"] = []
            if "attributes" not in edge:
                edge["attributes"] = []
            if len(edge.get("description", "")) > 100:
                edge["description"] = edge["description"][:97] + "..."
            # Drop source_targets referencing non-existent or garbled type names
            edge["source_targets"] = [
                st for st in edge["source_targets"]
                if isinstance(st, dict)
                and st.get("source", "") in valid_type_names
                and st.get("target", "") in valid_type_names
            ]

        # Remove edge types with no valid source_targets left
        result["edge_types"] = [
            e for e in result["edge_types"]
            if isinstance(e, dict)
            and self._is_clean_identifier(e.get("name", ""))
            and e.get("source_targets")
        ]

        # Limit: max 10 custom entity types, max 10 custom edge types
        MAX_ENTITY_TYPES = 10
        MAX_EDGE_TYPES = 10

        # Fallback type definitions
        person_fallback = {
            "name": "Person",
            "description": "Any individual person not fitting other specific person types.",
            "attributes": [
                {"name": "full_name", "type": "text", "description": "Full name of the person"},
                {"name": "role", "type": "text", "description": "Role or occupation"}
            ],
            "examples": ["ordinary citizen", "anonymous netizen"]
        }

        organization_fallback = {
            "name": "Organization",
            "description": "Any organization not fitting other specific organization types.",
            "attributes": [
                {"name": "org_name", "type": "text", "description": "Name of the organization"},
                {"name": "org_type", "type": "text", "description": "Type of organization"}
            ],
            "examples": ["small business", "community group"]
        }

        # Check if fallback types already exist
        entity_names = {e["name"] for e in result["entity_types"]}
        has_person = "Person" in entity_names
        has_organization = "Organization" in entity_names

        # Fallback types to add
        fallbacks_to_add = []
        if not has_person:
            fallbacks_to_add.append(person_fallback)
        if not has_organization:
            fallbacks_to_add.append(organization_fallback)

        if fallbacks_to_add:
            current_count = len(result["entity_types"])
            needed_slots = len(fallbacks_to_add)

            # If adding would exceed 10, need to remove some existing types
            if current_count + needed_slots > MAX_ENTITY_TYPES:
                # Calculate how many to remove
                to_remove = current_count + needed_slots - MAX_ENTITY_TYPES
                # Remove from the end (preserve more important specific types at the front)
                result["entity_types"] = result["entity_types"][:-to_remove]

            # Add fallback types
            result["entity_types"].extend(fallbacks_to_add)

        # Final check to ensure limits are not exceeded (defensive programming)
        if len(result["entity_types"]) > MAX_ENTITY_TYPES:
            result["entity_types"] = result["entity_types"][:MAX_ENTITY_TYPES]

        if len(result["edge_types"]) > MAX_EDGE_TYPES:
            result["edge_types"] = result["edge_types"][:MAX_EDGE_TYPES]

        return result

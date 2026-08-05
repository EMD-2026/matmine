import json
import warnings
from typing import Literal, Self

from pydantic import BaseModel, RootModel, Field, field_validator, create_model
import pandas as pd

class RewrittenText(BaseModel):
    rewritten_text: str | None = Field(...)

class PropertyBase(BaseModel):
    def to_dict(self) -> dict[str, str | float]:
        return self.model_dump()

class MaterialDatasetBase(RootModel):
    @staticmethod
    def _norm_str(val: str) -> str:
        return val.strip().lower()

    @staticmethod
    def _norm_dict(d: dict[str, str]) -> dict[str, str]:
        return {k.strip().lower(): v.strip().lower() for k, v in d.items()}

    @field_validator('root', mode='after')
    def remove_duplicates(cls, root_values: list) -> list:
        unique_entries = []

        for new_entry in root_values:
            unique_props = []
            for prop in new_entry.properties:
                prop_exists = any(
                    cls._norm_str(p.property_name) == cls._norm_str(prop.property_name) and
                    p.value == prop.value and
                    cls._norm_str(p.unit) == cls._norm_str(prop.unit)
                for p in unique_props
                )
                if not prop_exists:
                    unique_props.append(prop)
                else:
                    warnings.warn(f"Internal duplicate property removed for {new_entry.material_name}: {prop.property_name}", UserWarning)

            new_entry.properties = unique_props

            match_found = False
            for existing_entry in unique_entries:
                if (cls._norm_str(existing_entry.material_name) == cls._norm_str(new_entry.material_name) and 
                    cls._norm_dict(existing_entry.discriminator) == cls._norm_dict(new_entry.discriminator)):

                    match_found = True

                    for new_prop in new_entry.properties:
                        prop_exists = any(
                            cls._norm_str(p.property_name) == cls._norm_str(new_prop.property_name) and
                            p.value == new_prop.value and
                            cls._norm_str(p.unit) == cls._norm_str(new_prop.unit)
                            for p in existing_entry.properties
                        )
                        
                        if not prop_exists:
                            existing_entry.properties.append(new_prop)
                        else:
                            warnings.warn(f"Duplicate property skipped during merge for {existing_entry.material_name}: {new_prop.property_name}", UserWarning)

                    break 

            if not match_found:
                unique_entries.append(new_entry)

        return unique_entries

    def update(self, other: Self) -> None:
        for new_entry in other.root:
            match_found = False

            for existing_entry in self.root:
                if (self._norm_str(existing_entry.material_name) == self._norm_str(new_entry.material_name) and 
                    self._norm_dict(existing_entry.discriminator) == self._norm_dict(new_entry.discriminator)):

                    match_found = True

                    for new_prop in new_entry.properties:
                        prop_exists = any(
                            self._norm_str(p.property_name) == self._norm_str(new_prop.property_name) and
                            p.value == new_prop.value and
                            self._norm_str(p.unit) == self._norm_str(new_prop.unit)
                            for p in existing_entry.properties
                        )
                        print(new_prop)
                        if not prop_exists:
                            existing_entry.properties.append(new_prop)
                        else:
                            warnings.warn(f"Duplicate property skipped for {existing_entry.material_name}: {new_prop.property_name}", UserWarning)

                    break 

            if not match_found:
                self.root.append(new_entry)

    def to_dataframe(self) -> pd.DataFrame:
        flat_data = []
        for entry in self.root:
            for prop in entry.properties:
                flat_data.append({
                    'material_name': entry.material_name,
                    'discriminator': json.dumps(entry.discriminator), 
                    'property_name': prop.property_name,
                    'value': prop.value,
                    'unit': prop.unit
                })
        return pd.DataFrame(flat_data)

    def to_markdown(self) -> str:
        df = self.to_dataframe()
        return df.to_markdown(index=False, tablefmt='github')

    def __len__(self) -> int:
        return len(self.root)
    
    def __bool__(self) -> bool:
        return len(self.root) > 0
        
    def __str__(self) -> str:
        return self.to_markdown()

def create_material_dataset(property_names: list[str]) -> RootModel:
    fields_to_create = {
        'property_name': (Literal[*property_names], Field(...)),
        'value': (float, Field(...)),
        'unit': (str, Field(...)),
    }
    Property= create_model('Property', **fields_to_create, __base__=PropertyBase)
    
    fields_to_create = {
        'material_name': (str, Field(...)),
        'discriminator': (dict[str, str], Field(default_factory=dict)),
        'properties': (list[Property], Field(..., min_length=1))
    }
    MaterialData = create_model('MaterialData', **fields_to_create)

    class MaterialDataset(MaterialDatasetBase):
        root: list[MaterialData] = Field(default_factory=list)

    return MaterialDataset

"""The silver tables: what each reads, how it is built, and its contract (D-038).

The build order follows from ``inputs``; adding a table means adding an entry here
and its build function, nothing in the harness.
"""

from __future__ import annotations

from scripts.silver import nodes, schemas, target, weather
from scripts.silver.build import PartedBuild, SilverTable, WholeBuild
from scripts.silver.config import SilverConfig
from scripts.silver.nodes import DETAIL, FARMS, FC, GROUP, NODE, REGIONS, TURBINES
from scripts.silver.target import CURTAILMENT
from scripts.silver.time import TIME

# ERA5 sources are configuration; the registry declares the default ones as inputs.
ERA5_SOURCES = SilverConfig().era5_sources

TABLES: dict[str, SilverTable] = {
    table.name: table
    for table in [
        SilverTable(
            name="node_members",
            inputs=(f"bronze/{FC}", f"bronze/{DETAIL}"),
            schema=schemas.NodeMembers,
            keys=(NODE,),
            build=WholeBuild(nodes.build_node_members),
        ),
        SilverTable(
            name="plants",
            inputs=(f"bronze/{DETAIL}", "silver/node_members"),
            schema=schemas.Plants,
            keys=("plant",),
            build=WholeBuild(nodes.build_plants),
        ),
        SilverTable(
            name="turbines",
            inputs=(f"bronze/{TURBINES}", "silver/plants"),
            schema=schemas.Turbines,
            keys=("ceg_key", "turbine"),
            build=WholeBuild(nodes.build_turbines),
        ),
        SilverTable(
            name="nodes",
            inputs=(
                f"bronze/{FC}",
                f"bronze/{FARMS}",
                f"bronze/{REGIONS}",
                "silver/node_members",
                "silver/plants",
                "silver/turbines",
            ),
            schema=schemas.Nodes,
            keys=(GROUP,),
            build=WholeBuild(nodes.build_nodes),
        ),
        SilverTable(
            name="ons_node_halfhour",
            inputs=(f"bronze/{CURTAILMENT}", f"bronze/{DETAIL}"),
            schema=schemas.OnsNodeHalfhour,
            keys=(NODE, TIME),
            build=PartedBuild(
                target.build_ons_node_halfhour, parts=target.half_hour_months
            ),
        ),
        SilverTable(
            name="ons_node_hour",
            inputs=(f"bronze/{FC}", "silver/node_members", "silver/ons_node_halfhour"),
            schema=schemas.OnsNodeHour,
            keys=(NODE, TIME),
            build=PartedBuild(
                target.build_ons_node_hour,
                parts=target.node_batches,
                prepare=target.target_nodes,
            ),
        ),
        SilverTable(
            name="node_hour",
            inputs=("silver/node_members", "silver/nodes", "silver/ons_node_hour"),
            schema=schemas.NodeHour,
            keys=(GROUP, TIME),
            build=PartedBuild(target.build_node_hour, prepare=target.group_context),
            grid_entity=GROUP,
        ),
        SilverTable(
            name="node_weather_hour",
            inputs=(*(f"bronze/{s}" for s in ERA5_SOURCES), "silver/nodes"),
            schema=schemas.NodeWeatherHour,
            keys=(GROUP, TIME),
            build=PartedBuild(
                weather.build_node_weather_hour, prepare=weather.weather_context
            ),
            grid_entity=GROUP,
        ),
    ]
}

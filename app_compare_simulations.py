from dash import Dash, html, dcc, callback, Output, Input
import pandas as pd
from dash import State
import forces_comparison_tab
import surface_slice_comparison_tab

# import custom_surface_slice_comparison_tab
# import pointprobe_comparison_tab
# import slices_tab
# import pointprobe_tab
# import pointprobe_vortex_tab
# import y250slice_tab
# import surface_tab
import dash_bootstrap_components as dbc

from simulation_database import simulations_database

app = Dash(
    __name__,
    suppress_callback_exceptions=True,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
)
app.title = "CFD Dashboard"

app.layout = html.Div(
    [
        html.H1(
            "Imperial Front Wing with Rotating Wheel CFD Analysis",
            style={"textAlign": "center"},
        ),
        html.Div("Select a CFD Simulation"),
        dcc.Dropdown(
            simulations_database["SimulationName"],
            simulations_database["SimulationName"][0],
            id="dropdown-selection-list-simulations",
            multi=True,
            persistence=True,  # ✅ enable state saving
            persistence_type="session",  # 'local', 'session', or 'memory'
        ),
        html.H2("Simulation Summary"),
        html.Div(
            id="simulation-summary-content",
            style={
                "whiteSpace": "pre",
                "fontFamily": "Courier New, monospace",
                "border": "1px solid black",
                "padding": "10px",
                "width": "400px",
            },
        ),
        dcc.Tabs(
            id="tabs-example",
            value="forces-tab",  # forces-tab is the default
            children=[
                dcc.Tab(label="Forces", value="forces-tab"),
                dcc.Tab(label="Y Normal Surface Slices", value="surface-slice-tab"),
                # dcc.Tab(label='Custom Y Normal Surface Slices', value='custom-surface-slice-tab'),
                # dcc.Tab(label='Point Probes', value='pointprobe-comparison-tab'),
            ],
        ),
        html.Div(id="tab-content"),
    ]
)


@callback(
    Output("simulation-summary-content", "children"),
    Input("dropdown-selection-list-simulations", "value"),
)
def update_text(list_simulations):

    for simulation_name in list_simulations:
        simulation_data = simulations_database.loc[
            simulations_database["SimulationName"] == simulation_name
        ].iloc[0]

    """
    simulation_data = simulations_database.loc[simulations_database['SimulationName'] == value].iloc[0]
    string = (
        "Simulation Summary\n\n"
        f"SolverNameTag : {simulation_data['SimulationNameTag']}\n"
        f"Solver : {simulation_data['Solver']}\n"
        f"Temporal : Unsteady"
    )
    """
    return list_simulations


@callback(Output("tab-content", "children"), Input("tabs-example", "value"))
def render_tab_content(tab):
    if tab == "forces-tab":
        return forces_comparison_tab.layout
    elif tab == "surface-slice-tab":
        return surface_slice_comparison_tab.layout
    # elif tab == 'custom-surface-slice-tab':
    #     return custom_surface_slice_comparison_tab.layout
    # elif tab == 'pointprobe-comparison-tab':
    #     return pointprobe_comparison_tab.layout
    else:
        return html.Div("Tab not found")


if __name__ == "__main__":
    app.run(debug=True)

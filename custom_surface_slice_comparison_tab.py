from dash import html, dcc, callback, Output, Input
import plotly.express as px
import pandas as pd
from simulation_database import simulations_database

# from CharLESForces import *
import plotly.graph_objects as go
import numpy as np
import scipy.signal
import scipy.io
from dash import State
import dash
from dash_extensions.javascript import assign as JsCode  # ✅ Correct import
from short_scripts.autocorrelation import *
import os
import pyvista as pv
import gc


def cart2pol(x, y):
    rho = np.sqrt(x**2 + y**2)
    phi = np.arctan2(y, x)
    return (rho, phi)


layout = html.Div(
    [
        html.H3("Custom Surface Slices Analysis"),
        html.Div(
            [
                # Controls column (30%)
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div(
                                    "Select PID:",
                                    style={"marginRight": "10px", "fontWeight": "bold"},
                                ),
                                dcc.Dropdown(
                                    ["Front Wing", "Wheel"],
                                    "Wheel",
                                    id="dropdown-selection-pid",
                                    persistence=True,  # ✅ enable state saving
                                    persistence_type="session",  # 'local', 'session', or 'memory'
                                    style={"width": "100%", "marginBottom": "20px"},
                                ),
                            ]
                        ),
                        html.Div(
                            [
                                html.Div(
                                    "Select Y Normal Slice:",
                                    style={"marginRight": "10px", "fontWeight": "bold"},
                                ),
                                dcc.Slider(
                                    id="slice-slider",
                                    min=-800,
                                    max=0,
                                    step=10,
                                    value=-250,
                                    marks={
                                        i: str(i) + "mm" for i in range(-800, 1, 100)
                                    },
                                ),
                            ]
                        ),
                        html.Div(
                            [
                                dcc.Dropdown(
                                    ["Avg Cp", "Avg Cf", "Avg Cfx"],
                                    "Avg Cp",
                                    id="dropdown-selection-variable",
                                    persistence=True,  # ✅ enable state saving
                                    persistence_type="session",  # 'local', 'session', or 'memory'
                                    style={"width": "100%", "marginBottom": "20px"},
                                )
                            ]
                        ),
                        html.Div(
                            html.Button(
                                "Update Plots",
                                id="update-button1",
                                n_clicks=0,
                                style={"padding": "10px 20px"},
                            ),
                            style={"textAlign": "center", "marginTop": "20px"},
                        ),
                    ],
                    style={
                        "width": "30%",
                        "padding": "10px",
                        "boxSizing": "border-box",
                        "border": "1px solid black",
                    },
                ),
                # Graph column (70%)
                html.Div(
                    [dcc.Graph(id="custom-slice-graph1")],
                    style={
                        "width": "100%",
                        "padding": "10px",
                        "boxSizing": "border-box",
                        "border": "1px solid black",
                    },
                ),
            ],
            style={"display": "flex", "flexDirection": "row", "width": "100%"},
        ),
        html.Div(
            [
                # html.Div([dcc.Graph(id='forces-graph4')], style={'flex': 1, 'border': '1px solid black', 'padding': '10px'}),
                # html.Div([dcc.Graph(id='forces-graph2')], style={'flex': 1, 'border': '1px solid black', 'padding': '10px'}),
                # html.Div([dcc.Graph(id='forces-graph3')], style={'flex': 1, 'border': '1px solid black', 'padding': '10px'})
            ],
            style={"display": "flex", "gap": "10px"},
        ),
    ]
)


# Example callback (if needed)
@callback(
    Output("custom-slice-graph1", "figure"),
    Input("update-button1", "n_clicks"),  # Only trigger on button click
    State("dropdown-selection-list-simulations", "value"),
    State("dropdown-selection-pid", "value"),
    State("slice-slider", "value"),
    State("dropdown-selection-variable", "value"),
)
def update_forces_graph(n_clicks, list_sim_name, pid, slice_name, variable):
    if n_clicks == 0:
        # Prevent update on initial load
        raise dash.exceptions.PreventUpdate
    print("update figure")
    fig1 = go.Figure()
    for i in range(len(list_sim_name)):
        sim_name = list_sim_name[i]
        simulation_path = simulations_database.loc[
            simulations_database["SimulationName"] == sim_name
        ].iloc[0]["Path"]
        solver = simulations_database.loc[
            simulations_database["SimulationName"] == sim_name
        ].iloc[0]["Solver"]

        if solver == "CharLES":
            if pid == "Wheel":
                file = (
                    simulation_path + "/vtk_export/surfaceWheel/surface_data_wheel.case"
                )
            else:
                pass
        elif solver == "Nektar++":
            if pid == "Wheel":
                if variable in ["Avg Cp"]:
                    file = (
                        simulation_path
                        + "/surfaces/vtu_files/pressure_velocity/LWF_tyre_main_surf_avg.vtu"
                    )
                    print(file)
                elif variable in ["Avg Cf", "Avg Cfx"]:
                    file = (
                        simulation_path
                        + "/surfaces/vtu_files/wall_shear_stress/LWF_tyre_main-wss_avg.vtu"
                    )
                    print(file)
            else:
                pass

        dataset = pv.read(file)

        if file.split(".")[-1] == "case":
            # mesh = dataset[0]
            mesh = dataset.combine()
        else:  # if vtp file
            mesh = dataset

        y_target = slice_name / 1000
        # Define your plane
        origin = np.array([0, y_target, 0])  # A point on the plane
        normal = np.array(
            [0, 1, 0]
        )  # Plane normal vector (should be unit-length ideally)
        normal = normal / np.linalg.norm(normal)

        # Compute signed distance from plane for each point
        points = mesh.points
        distances = np.dot(points - origin, normal)

        # Add distances to mesh as scalar field
        mesh["distance_to_plane"] = distances

        # Define tolerance (e.g., within ±0.01 units from plane)
        tolerance = 0.001

        # Extract a narrow band (like a thickened slice)
        slice_band = mesh.threshold(
            [-tolerance, tolerance], scalars="distance_to_plane"
        )

        # Optionally extract surface edges if you want an intersection-like curve
        edges = slice_band.extract_feature_edges(boundary_edges=True)

        del mesh
        del dataset
        gc.collect()

        x = slice_band.points[:, 0]
        y = slice_band.points[:, 1]
        z = slice_band.points[:, 2]

        if solver == "CharLES":
            if variable == "Avg Cp":
                outputvariable = slice_band.point_data["PROJ<AVG<P>>"] / (
                    0.5 * 1.2 * 12.5 * 12.5
                )
            elif variable == "Avg Cf":
                outputvariable = slice_band.point_data["AVG<TAU_WALL<>>"] / (
                    0.5 * 1.2 * 12.5 * 12.5
                )
            elif variable == "Avg Cfx":
                outputvariable = slice_band.point_data["AVG<TAU_WALL<0>>"] / (
                    0.5 * 1.2 * 12.5 * 12.5
                )
            else:
                pass
        elif solver == "Nektar++":
            if variable == "Avg Cp":
                outputvariable = slice_band.point_data["p"] / (0.5 * 1.0 * 1 * 1)
            elif variable == "Avg Cf":
                outputvariable = slice_band.point_data["Shear_mag"] / (
                    0.5 * 1.0 * 1 * 1
                )
            elif variable == "Avg Cfx":
                outputvariable = slice_band.point_data["Shear_x"] / (0.5 * 1.0 * 1 * 1)
            else:
                pass

        if pid == "Wheel":
            rho, phi = cart2pol(x - 0.0452, z - 0.2853)
            angle = 180 / np.pi * phi
            fig1.add_trace(
                go.Scatter(x=angle, y=outputvariable, mode="markers", name=sim_name)
            )
            fig1.update_layout(xaxis=dict(title="Angle [°]"))
        else:
            fig1.add_trace(
                go.Scatter(x=x, y=outputvariable, mode="markers", name=sim_name)
            )
            fig1.update_layout(xaxis=dict(title="x [m]"))

    fig1.update_layout(
        yaxis=dict(title=variable), title="Y = " + str(slice_name) + "mm"
    )

    return fig1

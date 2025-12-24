import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from utils import plot_prophet_forecast, plot_prophet_components, clean_data, create_prophet_model, make_forecast
import pandas as pd
import base64
import io

# Initialize the Dash app with a Bootstrap theme
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

# Global variable to store the uploaded dataframe
df_data = None

# Custom CSS styling for professional minimalist design
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            :root {
                --primary-dark: #242d51;
                --primary-accent: #601b4d;
                --gradient: linear-gradient(135deg, #242d51 0%, #601b4d 100%);
            }
            body {
                background: #f8f9fa;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }
            .main-header {
                background: var(--gradient);
                color: white;
                padding: 2rem 0;
                margin: -1rem -1rem 2rem -1rem;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            }
            .main-header h1 {
                margin: 0;
                font-weight: 300;
                letter-spacing: 1px;
            }
            .card {
                border: none;
                box-shadow: 0 2px 8px rgba(0,0,0,0.08);
                border-radius: 8px;
                transition: box-shadow 0.3s ease;
            }
            .card:hover {
                box-shadow: 0 4px 16px rgba(0,0,0,0.12);
            }
            .card-header {
                background: white;
                border-bottom: 2px solid var(--primary-dark);
                font-weight: 500;
                padding: 1rem 1.25rem;
            }
            .nav-tabs .nav-link {
                color: #666;
                border: none;
                padding: 0.75rem 1.5rem;
                transition: all 0.3s ease;
            }
            .nav-tabs .nav-link:hover {
                color: var(--primary-accent);
                background: #f8f9fa;
            }
            .nav-tabs .nav-link.active {
                color: white;
                background: var(--gradient);
                border-radius: 4px 4px 0 0;
            }
            .upload-area {
                background: white;
                border: 2px dashed #dee2e6;
                border-radius: 8px;
                transition: all 0.3s ease;
                cursor: pointer;
            }
            .upload-area:hover {
                border-color: var(--primary-accent);
                background: #f8f9fa;
            }
            .btn-primary {
                background: var(--gradient);
                border: none;
                padding: 0.75rem 2rem;
                font-weight: 500;
                letter-spacing: 0.5px;
                border-radius: 6px;
                transition: all 0.3s ease;
                box-shadow: 0 4px 12px rgba(96, 27, 77, 0.3);
            }
            .btn-primary:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 16px rgba(96, 27, 77, 0.4);
            }
            .form-label {
                font-weight: 500;
                color: var(--primary-dark);
                margin-bottom: 0.5rem;
                font-size: 0.9rem;
            }
            .Select-control, .form-control {
                border-radius: 6px;
                border-color: #dee2e6;
                transition: border-color 0.3s ease;
            }
            .Select-control:focus, .form-control:focus {
                border-color: var(--primary-accent);
                box-shadow: 0 0 0 0.2rem rgba(96, 27, 77, 0.15);
            }
            .alert {
                border-radius: 6px;
                border: none;
            }
            .footer-text {
                color: #6c757d;
                font-size: 0.85rem;
            }
            .custom-switch .custom-control-input:checked ~ .custom-control-label::before {
                background-color: var(--primary-accent);
                border-color: var(--primary-accent);
            }
            .graph-container {
                background: white;
                border-radius: 8px;
                padding: 1rem;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Dummy data for graphs
def create_dummy_line_chart():
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[1, 2, 3, 4, 5],
        y=[10, 15, 13, 17, 20],
        mode='lines+markers',
        name='Forecast'
    ))
    fig.update_layout(
        title="Time Series Forecast",
        xaxis_title="Time Period",
        yaxis_title="Value",
        template="plotly_white",
        height=400
    )
    return fig

def create_dummy_bar_chart():
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=['Q1', 'Q2', 'Q3', 'Q4'],
        y=[25, 30, 28, 35],
        marker_color='indianred'
    ))
    fig.update_layout(
        title="Summary Metrics",
        xaxis_title="Quarter",
        yaxis_title="Value",
        template="plotly_white",
        height=400
    )
    return fig

# Create the layout
app.layout = dbc.Container([
    # Header
    html.Div([
        dbc.Container([
            html.H1("Prophet Forecast Dashboard", className="text-center"),
            html.P("Advanced Time Series Forecasting", className="text-center mb-0", style={'opacity': '0.9', 'font-size': '1.1rem'})
        ])
    ], className="main-header"),
    
    # Tabs for input parameters
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("Settings", className="mb-0")),
                dbc.CardBody([
                    dbc.Tabs([
                        dbc.Tab(
                            html.Div([
                                ##Add the following: File loader, date picker (end date), date column selector, value column selector, country selector
                                html.Div([
                                    dbc.Label("Upload Data File", className="form-label"),
                                    dcc.Upload(
                                        id='upload-data',
                                        children=html.Div([
                                            html.Div([
                                                html.I(className="fas fa-cloud-upload-alt", style={'fontSize': '2rem', 'marginBottom': '0.5rem', 'color': '#601b4d'}),
                                                html.Div('Drag and Drop or Click to Select CSV File', style={'fontSize': '0.95rem', 'color': '#666'})
                                            ], style={'display': 'flex', 'flexDirection': 'column', 'alignItems': 'center'})
                                        ]),
                                        className='upload-area',
                                        style={
                                            'width': '100%',
                                            'padding': '2rem',
                                            'marginBottom': '1rem'
                                        },
                                        multiple=False,
                                        accept='.csv'
                                    ),
                                    html.Div(id='upload-feedback', style={'marginBottom': '1rem'}),
                                    dbc.Label("Date Column", className="form-label"),
                                    dcc.Dropdown(
                                        id='date-column-dropdown',
                                        options=[],
                                        placeholder="Select date column",
                                        style={'marginBottom': '1.25rem'}
                                    ),
                                    dbc.Label("Value Column", className="form-label"),
                                    dcc.Dropdown(
                                        id='value-column-dropdown',
                                        options=[],
                                        placeholder="Select value column",
                                        style={'marginBottom': '1.25rem'}
                                    ),
                                    dbc.Label("Forecast Frequency", className="form-label"),
                                    dcc.Dropdown(
                                        id='date-frequency-dropdown',
                                        options=[
                                            {'label': 'Daily', 'value': 'D'},
                                            {'label': 'Weekly', 'value': 'W'},
                                            {'label': 'Monthly', 'value': 'MS'},
                                            {'label': 'Quarterly', 'value': 'Q'}
                                        ],
                                        placeholder="Select frequency",
                                        style={'marginBottom': '1.25rem'}
                                    ),
                                    dbc.Label("Forecast Periods", className="form-label"),
                                    dbc.Input(
                                        id='periods-input',
                                        type='number',
                                        min=1,
                                        step=1,
                                        value=30,
                                        style={'marginBottom': '1.25rem'}
                                    ),
                                    dbc.Label("Country (Optional)", className="form-label"),
                                    dcc.Dropdown(
                                        id='country-dropdown',
                                        options=[
                                            #Argentina, Brazil, Chile, Ecuador, Guatemala, Mexico, Peru
                                            {'label':'Argentina', 'value':'AR',
                                            'label':'Brazil', 'value':'BR'},
                                            {'label':'Chile', 'value':'CL'},
                                            {'label':'Ecuador', 'value':'EC'},
                                            {'label':'Guatemala', 'value':'GT'},
                                            {'label':'Mexico', 'value':'MX'},
                                            {'label':'Peru', 'value':'PE'}
                                        ],
                                        placeholder="Select country for holidays",
                                        style={'marginBottom': '1rem'}
                                    )
                                ])
                            ]),
                            label="Data Settings",
                            tab_id="tab-1"
                        ),
                        dbc.Tab(
                            html.Div([
                                html.Div([
                                    dbc.Label("Changepoint Prior Scale", className="form-label"),
                                    dbc.Input(
                                        id='changepoint-prior-scale',
                                        type='number',
                                        value=0.05,
                                        min=0,
                                        step=0.01,
                                        style={'marginBottom': '1.25rem'}
                                    ),
                                    dbc.Label("Seasonality Prior Scale", className="form-label"),
                                    dbc.Input(
                                        id='seasonality-prior-scale',
                                        type='number',
                                        value=10.0,
                                        min=0,
                                        step=0.1,
                                        style={'marginBottom': '1.25rem'}
                                    ),
                                    dbc.Label("Holidays Prior Scale", className="form-label"),
                                    dbc.Input(
                                        id='holidays-prior-scale',
                                        type='number',
                                        value=10.0,
                                        min=0,
                                        step=0.1,
                                        style={'marginBottom': '1.25rem'}
                                    ),
                                    dbc.Label("Seasonality Mode", className="form-label"),
                                    dcc.Dropdown(
                                        id='seasonality-mode-dropdown',
                                        options=[
                                            {'label': 'Additive', 'value': 'additive'},
                                            {'label': 'Multiplicative', 'value': 'multiplicative'}
                                        ],
                                        value='additive',
                                        style={'marginBottom': '1rem'}
                                    )
                                ])
                            ]),
                            label="Basic Parameters",
                            tab_id="tab-2"
                        ),
                        dbc.Tab(
                            html.Div([
                                html.Div([
                                    dbc.Label("Changepoint Range", className="form-label"),
                                    dbc.Input(
                                        id='changepoint-range',
                                        type='number',
                                        value=0.8,
                                        min=0,
                                        max=1,
                                        step=0.01,
                                        style={'marginBottom': '1.25rem'}
                                    ),
                                    dbc.Label("Growth Model", className="form-label"),
                                    dcc.Dropdown(
                                        id='growth-dropdown',
                                        options=[
                                            {'label': 'Linear', 'value': 'linear'},
                                            {'label': 'Flat', 'value': 'flat'}
                                        ],
                                        value='linear',
                                        style={'marginBottom': '1.5rem'}
                                    ),
                                    html.Div([
                                        dbc.Label("Seasonality Options", className="form-label"),
                                        dbc.Checklist(
                                            options=[
                                                {"label": "Yearly Seasonality", "value": 1},
                                            ],
                                            value=[1],
                                            id="yearly-seasonality-checklist",
                                            switch=True,
                                            style={'marginBottom': '0.75rem'}
                                        ),
                                        dbc.Checklist(
                                            options=[
                                                {"label": "Weekly Seasonality", "value": 1},
                                            ],
                                            value=[],
                                            id="weekly-seasonality-checklist",
                                            switch=True,
                                            style={'marginBottom': '0.75rem'}
                                        ),
                                        dbc.Checklist(
                                            options=[
                                                {"label": "Daily Seasonality", "value": 1},
                                            ],
                                            value=[],
                                            id="daily-seasonality-checklist",
                                            switch=True,
                                            style={'marginBottom': '0.75rem'}
                                        )
                                    ])
                                ])
                            ]),
                            label="Advanced Parameters",
                            tab_id="tab-3"
                        ),
                        dbc.Tab(
                            html.Div([
                                html.Div([
                                    html.I(className="fas fa-chart-line", style={'fontSize': '3rem', 'color': '#dee2e6', 'marginBottom': '1rem'}),
                                    html.P("Outlier detection and handling options", className="text-muted mb-1"),
                                    html.P("Coming soon", style={'fontSize': '0.85rem', 'color': '#adb5bd'})
                                ], className="text-center", style={'padding': '3rem 0'})
                            ]),
                            label="Outliers",
                            tab_id="tab-4"
                        ),
                        dbc.Tab(
                            html.Div([
                                html.Div([
                                    html.I(className="fas fa-download", style={'fontSize': '3rem', 'color': '#dee2e6', 'marginBottom': '1rem'}),
                                    html.P("Export forecast results and visualizations", className="text-muted mb-1"),
                                    html.P("Coming soon", style={'fontSize': '0.85rem', 'color': '#adb5bd'})
                                ], className="text-center", style={'padding': '3rem 0'})
                            ]),
                            label="Export",
                            tab_id="tab-5"
                        ),
                    ], id="tabs", active_tab="tab-1")
                ])
            ], className="mb-4")
        ])
    ]),
    
    # Calculate Button
    dbc.Row([
        dbc.Col([
            dbc.Button(
                [html.I(className="fas fa-calculator", style={'marginRight': '0.5rem'}), "Generate Forecast"],
                id="calculate-button",
                color="primary",
                size="lg",
                className="w-100",
                style={'marginBottom': '2rem'}
            )
        ], width=12, lg=8, xl=6, className="mx-auto")
    ]),
    
    # Results Section with Graphs
    html.Div(id='results-section'),
    
    # Footer
    dbc.Row([
        dbc.Col([
            html.Hr(style={'marginTop': '3rem', 'marginBottom': '1.5rem', 'opacity': '0.3'}),
            html.P("Prophet Forecast Dashboard v1.0 | Built with Dash & Prophet", 
                   className="text-center footer-text mb-4"),
            html.P("Made with ❤️ by Adrian Landaverde",
                   className="text-center footer-text mb-4")
        ])
    ])
], fluid=True, style={'padding': '0 2rem 2rem 2rem', 'maxWidth': '1400px', 'margin': '0 auto'})

# Callback to handle file upload and update dropdowns
@app.callback(
    Output('upload-feedback', 'children'),
    Output('date-column-dropdown', 'options'),
    Output('value-column-dropdown', 'options'),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename'),
    prevent_initial_call=True
)
def update_output(contents, filename):
    global df_data
    
    if contents is None:
        return '', [], []
    
    try:
        # Parse the uploaded file
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        
        # Check if file is CSV
        if not filename.endswith('.csv'):
            return dbc.Alert("Error: Please upload a CSV file only.", color="danger"), [], []
        
        # Read the CSV file
        df_data = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
        
        # Get column names for dropdowns
        column_options = [{'label': col, 'value': col} for col in df_data.columns]
        
        # Success feedback
        feedback = dbc.Alert(
            f"Success! File '{filename}' uploaded successfully. {len(df_data)} rows and {len(df_data.columns)} columns loaded.",
            color="success"
        )
        
        return feedback, column_options, column_options
        
    except Exception as e:
        # Error feedback
        error_msg = dbc.Alert(
            f"Error processing file: {str(e)}",
            color="danger"
        )
        return error_msg, [], []
    
#Callback button that receives all the inputs and outputs the graphs
@app.callback(
    Output('results-section', 'children'),
    Input('calculate-button', 'n_clicks'),
    State('date-column-dropdown', 'value'),
    State('value-column-dropdown', 'value'),
    State('date-frequency-dropdown', 'value'),
    State('periods-input', 'value'),
    State('country-dropdown', 'value'),
    State('changepoint-prior-scale', 'value'),
    State('seasonality-prior-scale', 'value'),
    State('holidays-prior-scale', 'value'),
    State('seasonality-mode-dropdown', 'value'),
    State('changepoint-range', 'value'),
    State('growth-dropdown', 'value'),
    State('yearly-seasonality-checklist', 'value'),
    State('weekly-seasonality-checklist', 'value'),
    State('daily-seasonality-checklist', 'value'),
    prevent_initial_call=True
)
def update_graphs(n_clicks, date_col, value_col, date_freq, periods, country_code,
                changepoint_prior_scale, seasonality_prior_scale, holidays_prior_scale,
                seasonality_mode, changepoint_range, growth,
                yearly_seasonality, weekly_seasonality, daily_seasonality):
    global df_data
    
    if df_data is None or date_col is None or value_col is None:
        return html.Div()
    
    # Clean the data
    df_clean = clean_data(df_data, date_col, value_col)
    
    # Prepare Prophet parameters
    prophet_params = {
        'changepoint_prior_scale': changepoint_prior_scale,
        'seasonality_prior_scale': seasonality_prior_scale,
        'holidays_prior_scale': holidays_prior_scale,
        'seasonality_mode': seasonality_mode,
        'changepoint_range': changepoint_range,
        'growth': growth,
        'yearly_seasonality': bool(yearly_seasonality),
        'weekly_seasonality': bool(weekly_seasonality),
        'daily_seasonality': bool(daily_seasonality)
    }
    
    # Create and fit the Prophet model
    model = create_prophet_model(df_clean, prophet_params, country_code)
    
    # Make forecast
    forecast = make_forecast(model, periods, date_freq)
    
    # Generate plots
    main_fig = plot_prophet_forecast(model, forecast)
    secondary_fig = plot_prophet_components(model, forecast)
    
    # Return the complete results section with graphs
    return dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(
                    html.Div([
                        html.I(className="fas fa-chart-area", style={'marginRight': '0.75rem', 'color': '#601b4d'}),
                        html.Span("Forecast Results", style={'fontSize': '1.1rem', 'fontWeight': '500'})
                    ])
                ),
                dbc.CardBody([
                    # Main Graph
                    dbc.Row([
                        dbc.Col([
                            dcc.Loading(
                                id="loading-main",
                                type="circle",
                                color="#601b4d",
                                children=[
                                    html.Div([
                                        dcc.Graph(
                                            id='main-graph',
                                            figure=main_fig,
                                            config={'displayModeBar': True, 'displaylogo': False}
                                        )
                                    ], className="graph-container")
                                ]
                            )
                        ], width=12)
                    ], className="mb-4"),
                    
                    # Secondary Graph
                    dbc.Row([
                        dbc.Col([
                            dcc.Loading(
                                id="loading-secondary",
                                type="circle",
                                color="#601b4d",
                                children=[
                                    html.Div([
                                        dcc.Graph(
                                            id='secondary-graph',
                                            figure=secondary_fig,
                                            config={'displayModeBar': True, 'displaylogo': False}
                                        )
                                    ], className="graph-container")
                                ]
                            )
                        ], width=12)
                    ])
                ], style={'padding': '1.5rem'})
            ])
        ])
    ])

if __name__ == '__main__':
    app.run(debug=True)

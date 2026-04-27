import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np

def generate_beam_analysis(span=5.0, load=10000, width=0.15, height=0.30, material="Steel"):
    """
    Minimal prototype: Physics-based beam analysis + 3D visualization
    No ML, no LLM, no APIs - just pure physics visualization
    """
    
    # Material properties (Free - textbook values)
    E_map = {"Steel": 200e9, "Aluminum": 70e9, "Titanium": 110e9}
    yield_map = {"Steel": 250e6, "Aluminum": 150e6, "Titanium": 800e9}
    
    E = E_map.get(material, 200e9)
    yield_strength = yield_map.get(material, 250e6)
    
    # Physics calculations (Euler-Bernoulli)
    I = width * height**3 / 12  # Moment of inertia
    M_max = load * span / 4      # Max moment (center load)
    sigma_max = M_max * (height/2) / I  # Max stress
    delta_max = (load * span**3) / (48 * E * I)  # Max deflection
    
    safety_factor = yield_strength / sigma_max
    
    return {
        "sigma_max": sigma_max,
        "delta_max": delta_max,
        "safety_factor": safety_factor,
        "I": I,
        "E": E
    }

def create_3d_prototype(span=5.0, width=0.15, height=0.30, material="Steel"):
    """Create interactive 3D visualization"""
    
    # Get physics results
    results = generate_beam_analysis(span=span, material=material)
    sigma_max = results["sigma_max"] / 1e6  # MPa
    delta_max = results["delta_max"] * 1000  # mm
    
    # Create mesh for beam surface
    x = np.linspace(0, span, 30)
    z = np.linspace(-height/2, height/2, 15)
    X, Z = np.meshgrid(x, z)
    
    # Stress distribution: linear through height, constant along length (simplified)
    # sigma = sigma_max * (z / (height/2))
    Stress = sigma_max * (Z / (height/2))
    
    # Deflection shape (parabolic for center load)
    x_def = np.linspace(0, span, 30)
    y_def = np.linspace(-width/2, width/2, 10)
    X_def, Y_def = np.meshgrid(x_def, y_def)
    
    # Deflection curve (scaled up 100x for visibility)
    delta_shape = 4 * delta_max * (X_def/span) * (1 - X_def/span)
    
    # Create figure
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f'📊 Stress Distribution (Max: {sigma_max:.1f} MPa)',
            f'🔧 Deflection (Max: {delta_max:.2f} mm)'
        ),
        specs=[[{'type': 'surface'}, {'type': 'surface'}]]
    )
    
    # Left: Stress heatmap
    colorscale = [[0, 'blue'], [0.5, 'yellow'], [1, 'red']]
    
    fig.add_trace(
        go.Surface(
            x=X, y=np.zeros_like(X), z=Z,
            surfacecolor=Stress,
            colorscale='RdYlBu_r',
            cmin=-sigma_max, cmax=sigma_max,
            colorbar=dict(title='Stress (MPa)', x=0.45),
            name='Stress',
            showscale=True
        ),
        row=1, col=1
    )
    
    # Add wireframe effect for edges
    fig.add_trace(
        go.Scatter3d(
            x=[0, span], y=[0, 0], z=[height/2, height/2],
            mode='lines', line=dict(color='black', width=4),
            showlegend=False
        ),
        row=1, col=1
    )
    
    # Right: Deflection (exaggerated)
    fig.add_trace(
        go.Surface(
            x=X_def, y=Y_def, z=delta_shape,
            colorscale='Viridis',
            colorbar=dict(title='Deflection (mm)', x=1.0),
            name='Deflection',
            showscale=True,
            opacity=0.8
        ),
        row=1, col=2
    )
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=f'🏗️ StructGen Prototype: {material} Beam ({span}m span)<br>' +
                 f'<sub>Safety Factor: {results["safety_factor"]:.2f} | ' +
                 f'Max Stress: {sigma_max:.1f} MPa | ' +
                 f'Deflection: {delta_max:.2f} mm</sub>',
            font=dict(size=20)
        ),
        scene=dict(
            xaxis_title='Length (m)',
            yaxis_title='Width (m)',
            zaxis_title='Height (m)',
            aspectmode='manual',
            aspectratio=dict(x=2, y=0.5, z=0.5),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))
        ),
        scene2=dict(
            xaxis_title='Length (m)',
            yaxis_title='Width (m)',
            zaxis_title='Deflection (mm) × 100',
            aspectmode='manual',
            aspectratio=dict(x=2, y=0.5, z=1),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0))
        ),
        width=1400,
        height=700,
        template='plotly_dark'
    )
    
    return fig, results

if __name__ == "__main__":
    print("🔧 Generating Structural Analysis Prototype...")
    print("=" * 50)
    
    # Test different configurations
    configs = [
        {"material": "Steel", "span": 5.0, "height": 0.30},
        {"material": "Aluminum", "span": 5.0, "height": 0.40},  # Needs to be bigger
    ]
    
    for i, config in enumerate(configs):
        print(f"\n⚙️  Config {i+1}: {config['material']}, {config['span']}m span")
        
        fig, results = create_3d_prototype(
            span=config['span'],
            height=config['height'],
            material=config['material']
        )
        
        # Save as HTML
        filename = f"prototype_{config['material']}.html"
        fig.write_html(filename)
        print(f"✅ Saved: {filename}")
        print(f"📊 Max Stress: {results['sigma_max']/1e6:.1f} MPa")
        print(f"🔧 Max Deflection: {results['delta_max']*1000:.2f} mm")
        print(f"🛡️  Safety Factor: {results['safety_factor']:.2f}")
        
        if results['safety_factor'] < 1.0:
            print("⚠️  WARNING: Design fails (SF < 1.0)")
        elif results['safety_factor'] < 2.0:
            print("⚡ Marginal design (1.0 < SF < 2.0)")
        else:
            print("✅ Safe design (SF > 2.0)")
    
    print("\n" + "=" * 50)
    print("🚀 Open the HTML files in your browser to see 3D visualization")
    print("🖱️  Rotate, zoom, and pan with your mouse")
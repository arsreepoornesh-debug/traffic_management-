"""
GNN City-Wide Traffic Optimizer
Uses Graph Neural Network to coordinate multiple junctions across Chennai city
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.data import Data, Batch
import networkx as nx
import json
from typing import Dict, List, Optional, Tuple
import os


class GNNTrafficOptimizer(nn.Module):
    """
    Graph Neural Network for city-wide traffic optimization.
    Models junctions as nodes and roads as edges.
    """
    
    def __init__(self, input_dim: int = 6, hidden_dim: int = 64, 
                 output_dim: int = 1, num_layers: int = 3, dropout: float = 0.2):
        """
        Initialize GNN optimizer.
        
        Args:
            input_dim: Dimension of node features
            hidden_dim: Hidden layer dimension
            output_dim: Output dimension (1 for flow prediction)
            num_layers: Number of GNN layers
            dropout: Dropout rate
        """
        super(GNNTrafficOptimizer, self).__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Graph Convolutional Layers
        self.convs = nn.ModuleList()
        
        # First layer
        self.convs.append(GCNConv(input_dim, hidden_dim))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        # Output layer
        self.convs.append(GCNConv(hidden_dim, output_dim))
        
        # Edge feature processing
        self.edge_mlp = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass through GNN.
        
        Args:
            data: PyG Data object with graph structure
            
        Returns:
            Node-level predictions
        """
        x, edge_index = data.x, data.edge_index
        
        # Pass through GNN layers
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Final layer
        x = self.convs[-1](x, edge_index)
        
        return x


class CityTrafficOptimizer:
    """
    High-level interface for city-wide traffic optimization using GNN.
    Manages multiple junctions (Chennai: Guindy, Velachery, Adyar, Thiruvanmiyur, Tharamani, Saidapet).
    """
    
    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        """
        Initialize city traffic optimizer.
        
        Args:
            model_path: Path to saved model
            device: 'cpu' or 'cuda'
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = GNNTrafficOptimizer(
            input_dim=6,
            hidden_dim=64,
            output_dim=1,
            num_layers=3
        )
        
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Loaded GNN model from {model_path}")
        else:
            print("Using untrained GNN model")
        
        self.model.to(self.device)
        self.model.eval()
        
        # Chennai junctions
        self.junctions = {
            'Guindy': 0,
            'Velachery': 1,
            'Adyar': 2,
            'Thiruvanmiyur': 3,
            'Tharamani': 4,
            'Saidapet': 5
        }
        
        # Create city graph structure
        self.graph = self._create_chennai_graph()
    
    def _create_chennai_graph(self) -> nx.DiGraph:
        """
        Create graph structure for Chennai junctions.
        
        Returns:
            NetworkX directed graph
        """
        G = nx.DiGraph()
        
        # Add nodes (junctions)
        for name, idx in self.junctions.items():
            G.add_node(idx, name=name)
        
        # Add edges (roads connecting junctions)
        # Guindy <-> Velachery
        G.add_edge(0, 1, distance=5.2, capacity=100)
        G.add_edge(1, 0, distance=5.2, capacity=100)
        
        # Guindy <-> Adyar
        G.add_edge(0, 2, distance=6.5, capacity=120)
        G.add_edge(2, 0, distance=6.5, capacity=120)
        
        # Velachery <-> Adyar
        G.add_edge(1, 2, distance=6.8, capacity=90)
        G.add_edge(2, 1, distance=6.8, capacity=90)
        
        # Adyar <-> Thiruvanmiyur
        G.add_edge(2, 3, distance=4.5, capacity=110)
        G.add_edge(3, 2, distance=4.5, capacity=110)
        
        # Thiruvanmiyur <-> Tharamani
        G.add_edge(3, 4, distance=3.2, capacity=100)
        G.add_edge(4, 3, distance=3.2, capacity=100)
        
        # Tharamani <-> Saidapet
        G.add_edge(4, 5, distance=2.8, capacity=95)
        G.add_edge(5, 4, distance=2.8, capacity=95)
        
        # Saidapet <-> Guindy
        G.add_edge(5, 0, distance=5.5, capacity=105)
        G.add_edge(0, 5, distance=5.5, capacity=105)
        
        return G
    
    def update_junction_data(self, junction_name: str, vehicle_count: int,
                           congestion_level: str, ambulance_detected: bool,
                           signal_state: str, current_duration: int):
        """
        Update traffic data for a specific junction.
        
        Args:
            junction_name: Name of junction
            vehicle_count: Current vehicle count
            congestion_level: 'Low', 'Medium', or 'High'
            ambulance_detected: Boolean flag
            signal_state: 'green' or 'red'
            current_duration: Current signal duration
        """
        if junction_name not in self.junctions:
            raise ValueError(f"Unknown junction: {junction_name}")
        
        node_id = self.junctions[junction_name]
        
        # Encode congestion
        congestion_encoding = {'Low': 0, 'Medium': 1, 'High': 2}
        congestion_id = congestion_encoding.get(congestion_level, 1)
        
        # Update node attributes
        self.graph.nodes[node_id].update({
            'vehicle_count': vehicle_count,
            'congestion_level': congestion_level,
            'congestion_id': congestion_id,
            'ambulance_detected': ambulance_detected,
            'signal_state': signal_state,
            'current_duration': current_duration
        })
    
    def to_pyg_data(self) -> Data:
        """
        Convert NetworkX graph to PyTorch Geometric Data object.
        
        Returns:
            PyG Data object
        """
        # Get node features
        node_features = []
        node_ids = sorted(self.graph.nodes())
        
        for node_id in node_ids:
            node_data = self.graph.nodes[node_id]
            
            # Node feature vector: [vehicle_count, congestion_id, ambulance_flag,
            #                       signal_state, current_duration, utilization]
            vehicle_count = node_data.get('vehicle_count', 0)
            congestion_id = node_data.get('congestion_id', 1)
            ambulance = 1.0 if node_data.get('ambulance_detected', False) else 0.0
            signal_state = 1.0 if node_data.get('signal_state') == 'green' else 0.0
            current_duration = node_data.get('current_duration', 30) / 90.0  # Normalize
            utilization = min(vehicle_count / 50.0, 1.0)  # Assume capacity 50
            
            features = np.array([
                vehicle_count / 100.0,  # Normalized
                congestion_id / 2.0,    # Normalized
                ambulance,
                signal_state,
                current_duration,
                utilization
            ])
            node_features.append(features)
        
        node_feat_tensor = torch.FloatTensor(node_features)
        
        # Get edge indices
        edge_indices = []
        edge_features = []
        
        for edge in self.graph.edges():
            from_idx = node_ids.index(edge[0])
            to_idx = node_ids.index(edge[1])
            edge_indices.append([from_idx, to_idx])
            
            # Edge features: [distance, capacity, current_flow]
            edge_data = self.graph.edges[edge]
            distance = edge_data.get('distance', 1.0) / 10.0  # Normalize
            capacity = edge_data.get('capacity', 100) / 150.0  # Normalize
            current_flow = 0.5  # Placeholder
            
            edge_features.append([distance, capacity, current_flow])
        
        edge_index = torch.LongTensor(edge_indices).t().contiguous()
        edge_attr = torch.FloatTensor(edge_features)
        
        # Create PyG Data object
        data = Data(
            x=node_feat_tensor,
            edge_index=edge_index,
            edge_attr=edge_attr
        )
        
        return data
    
    def optimize_city_traffic(self) -> Dict:
        """
        Optimize traffic across all city junctions using GNN.
        
        Returns:
            Dictionary with optimization results and recommendations
        """
        # Convert to PyG format
        data = self.to_pyg_data()
        data = data.to(self.device)
        
        # Predict optimal flows
        with torch.no_grad():
            predictions = self.model(data)
        
        predictions_np = predictions.cpu().numpy().flatten()
        
        # Map predictions to junctions
        node_ids = sorted(self.graph.nodes())
        junction_predictions = {}
        
        for i, node_id in enumerate(node_ids):
            junction_name = self.graph.nodes[node_id]['name']
            junction_predictions[junction_name] = {
                'predicted_flow': float(predictions_np[i]),
                'current_data': {
                    'vehicle_count': self.graph.nodes[node_id].get('vehicle_count', 0),
                    'congestion_level': self.graph.nodes[node_id].get('congestion_level', 'Medium'),
                    'ambulance_detected': self.graph.nodes[node_id].get('ambulance_detected', False)
                }
            }
        
        # Generate coordination recommendations
        recommendations = self._generate_recommendations(junction_predictions)
        
        return {
            'junction_predictions': junction_predictions,
            'recommendations': recommendations,
            'network_status': self._analyze_network_status()
        }
    
    def _generate_recommendations(self, predictions: Dict) -> List[Dict]:
        """
        Generate coordination recommendations based on predictions.
        
        Args:
            predictions: Junction predictions from GNN
            
        Returns:
            List of recommendations
        """
        recommendations = []
        
        # Check for ambulance priority
        for junction_name, data in predictions.items():
            if data['current_data']['ambulance_detected']:
                recommendations.append({
                    'junction': junction_name,
                    'action': 'maintain_green',
                    'priority': 'high',
                    'reason': 'Ambulance detected - maintain green signal'
                })
        
        # Check for free-flow conditions
        low_traffic_junctions = [
            name for name, data in predictions.items()
            if data['current_data']['vehicle_count'] < 10 and
            data['current_data']['congestion_level'] == 'Low'
        ]
        
        if len(low_traffic_junctions) >= 2:
            recommendations.append({
                'junctions': low_traffic_junctions,
                'action': 'free_flow_mode',
                'priority': 'medium',
                'reason': 'Low traffic at multiple junctions - activate free-flow'
            })
        
        # Check for high congestion
        high_congestion = [
            name for name, data in predictions.items()
            if data['current_data']['congestion_level'] == 'High'
        ]
        
        if high_congestion:
            recommendations.append({
                'junctions': high_congestion,
                'action': 'increase_duration',
                'priority': 'high',
                'reason': 'High congestion detected - increase signal duration'
            })
        
        return recommendations
    
    def _graph_to_pyg(self, graph: nx.DiGraph) -> Data:
        """
        Convert NetworkX graph to PyG Data object.
        Helper method for training.
        
        Args:
            graph: NetworkX graph
            
        Returns:
            PyG Data object
        """
        # Get node features
        node_features = []
        node_ids = sorted(graph.nodes())
        
        for node_id in node_ids:
            node_data = graph.nodes[node_id]
            vehicle_count = node_data.get('vehicle_count', 0)
            congestion_id = node_data.get('congestion_id', 1)
            ambulance = 1.0 if node_data.get('ambulance_detected', False) else 0.0
            signal_state = 1.0 if node_data.get('signal_state') == 'green' else 0.0
            current_duration = node_data.get('current_duration', 30) / 90.0
            utilization = min(vehicle_count / 50.0, 1.0)
            
            features = np.array([
                vehicle_count / 100.0,
                congestion_id / 2.0,
                ambulance,
                signal_state,
                current_duration,
                utilization
            ])
            node_features.append(features)
        
        node_feat_tensor = torch.FloatTensor(node_features)
        
        # Get edge indices
        edge_indices = []
        edge_features = []
        
        for edge in graph.edges():
            from_idx = node_ids.index(edge[0])
            to_idx = node_ids.index(edge[1])
            edge_indices.append([from_idx, to_idx])
            
            edge_data = graph.edges[edge]
            distance = edge_data.get('distance', 1.0) / 10.0
            capacity = edge_data.get('capacity', 100) / 150.0
            current_flow = 0.5
            
            edge_features.append([distance, capacity, current_flow])
        
        edge_index = torch.LongTensor(edge_indices).t().contiguous()
        edge_attr = torch.FloatTensor(edge_features)
        
        return Data(x=node_feat_tensor, edge_index=edge_index, edge_attr=edge_attr)
    
    def train(self, graphs: List[nx.DiGraph], targets: List[Dict],
              epochs: int = 100, learning_rate: float = 0.01,
              batch_size: int = 32, save_path: str = "data/models/gnn_traffic.pth"):
        """
        Train the GNN model on graph data.
        
        Args:
            graphs: List of NetworkX graphs
            targets: List of target dictionaries (node-level targets)
            epochs: Number of training epochs
            learning_rate: Learning rate
            batch_size: Batch size
            save_path: Path to save trained model
        """
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        
        # Convert graphs to PyG format
        data_list = [self._graph_to_pyg(g) for g in graphs]
        
        # Create target tensors
        target_list = []
        for i, target_dict in enumerate(targets):
            node_ids = sorted(graphs[i].nodes())
            targets_array = np.array([target_dict.get(nid, 0.0) for nid in node_ids])
            target_list.append(torch.FloatTensor(targets_array))
        
        print(f"Training GNN model on {len(graphs)} graphs...")
        
        for epoch in range(epochs):
            total_loss = 0.0
            num_batches = 0
            
            # Batch processing
            for i in range(0, len(data_list), batch_size):
                batch_data = Batch.from_data_list(data_list[i:i+batch_size])
                batch_targets = torch.cat(target_list[i:i+batch_size])
                
                batch_data = batch_data.to(self.device)
                batch_targets = batch_targets.to(self.device)
                
                optimizer.zero_grad()
                predictions = self.model(batch_data)
                loss = criterion(predictions.squeeze(), batch_targets)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
        
        # Save model
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(self.model.state_dict(), save_path)
        print(f"Model saved to {save_path}")
        self.model.eval()
    
    def _analyze_network_status(self) -> Dict:
        """Analyze overall network status."""
        total_vehicles = sum(
            self.graph.nodes[node].get('vehicle_count', 0)
            for node in self.graph.nodes()
        )
        
        ambulance_junctions = [
            self.graph.nodes[node]['name']
            for node in self.graph.nodes()
            if self.graph.nodes[node].get('ambulance_detected', False)
        ]
        
        return {
            'total_vehicles': total_vehicles,
            'ambulance_junctions': ambulance_junctions,
            'num_junctions': len(self.junctions),
            'network_utilization': total_vehicles / (len(self.junctions) * 50) if len(self.junctions) > 0 else 0  # Assume 50 per junction
        }
    
    def save_graph_structure(self, path: str = "data/traffic_graph.json"):
        """Save graph structure to JSON."""
        graph_data = {
            'nodes': [
                {
                    'id': node,
                    'name': self.graph.nodes[node]['name'],
                    'data': {
                        k: v for k, v in self.graph.nodes[node].items()
                        if k != 'name'
                    }
                }
                for node in self.graph.nodes()
            ],
            'edges': [
                {
                    'from': edge[0],
                    'to': edge[1],
                    'data': dict(self.graph.edges[edge])
                }
                for edge in self.graph.edges()
            ]
        }
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(graph_data, f, indent=2)
        
        print(f"Graph structure saved to {path}")


if __name__ == "__main__":
    # Test the optimizer
    optimizer = CityTrafficOptimizer()
    
    # Update junction data
    optimizer.update_junction_data('Guindy', 35, 'High', False, 'green', 45)
    optimizer.update_junction_data('Velachery', 12, 'Low', False, 'red', 30)
    optimizer.update_junction_data('Adyar', 15, 'Low', False, 'red', 25)
    optimizer.update_junction_data('Thiruvanmiyur', 28, 'Medium', True, 'green', 60)
    optimizer.update_junction_data('Tharamani', 22, 'Medium', False, 'green', 40)
    optimizer.update_junction_data('Saidapet', 18, 'Low', False, 'red', 30)
    
    # Optimize
    results = optimizer.optimize_city_traffic()
    print("\nOptimization Results:")
    print(json.dumps(results, indent=2))


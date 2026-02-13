"""
Neo4j Client for Graph Persistence
====================================
Persists P&ID connectivity graph to Neo4j database.
"""

from typing import List, Dict, Any, Optional

try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False


class Neo4jClient:
    """
    Neo4j database client for P&ID graph persistence.
    
    Stores symbols, lines, and connections in a Neo4j graph database.
    """
    
    def __init__(self,
                 uri: str = "bolt://localhost:7687",
                 user: str = "neo4j",
                 password: str = "pidpassword123",
                 database: str = "neo4j"):
        """
        Initialize Neo4j connection.
        
        Args:
            uri: Neo4j Bolt URI
            user: Database user
            password: Database password
            database: Database name
        """
        if not NEO4J_AVAILABLE:
            raise ImportError("neo4j package not installed. "
                            "Install with: pip install neo4j")
        
        self.uri = uri
        self.user = user
        self.password = password
        self.database = database
        self._driver = None
    
    @property
    def driver(self):
        """Lazy-load the Neo4j driver."""
        if self._driver is None:
            self._driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password)
            )
        return self._driver
    
    def test_connection(self) -> bool:
        """Test if Neo4j connection is working."""
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run("RETURN 1 as n")
                return result.single()["n"] == 1
        except Exception as e:
            print(f"Neo4j connection failed: {e}")
            return False
    
    def clear_pid(self, pid_id: str):
        """Clear all nodes and edges for a P&ID."""
        with self.driver.session(database=self.database) as session:
            session.run(
                "MATCH (n {pid_id: $pid_id}) DETACH DELETE n",
                pid_id=pid_id
            )
    
    def persist_graph(self,
                      graph,
                      pid_id: str,
                      clear_existing: bool = True) -> Dict[str, int]:
        """
        Persist a NetworkX graph to Neo4j.
        
        Args:
            graph: NetworkX graph to persist
            pid_id: P&ID identifier
            clear_existing: Clear existing data for this P&ID
            
        Returns:
            Statistics dictionary
        """
        if clear_existing:
            self.clear_pid(pid_id)
        
        stats = {"symbols": 0, "lines": 0, "edges": 0}
        
        with self.driver.session(database=self.database) as session:
            # Create symbol nodes
            for node_id, data in graph.nodes(data=True):
                if data.get("type") == "symbol":
                    bbox = data.get("bbox")
                    session.run("""
                        CREATE (s:Symbol {
                            node_id: $node_id,
                            pid_id: $pid_id,
                            label: $label,
                            score: $score,
                            text: $text,
                            topX: $topX,
                            topY: $topY,
                            bottomX: $bottomX,
                            bottomY: $bottomY
                        })
                    """,
                        node_id=node_id,
                        pid_id=pid_id,
                        label=data.get("label", ""),
                        score=data.get("score", 0.0),
                        text=data.get("text"),
                        topX=bbox.topX if bbox else 0,
                        topY=bbox.topY if bbox else 0,
                        bottomX=bbox.bottomX if bbox else 0,
                        bottomY=bbox.bottomY if bbox else 0
                    )
                    stats["symbols"] += 1
                
                elif data.get("type") == "line":
                    segment = data.get("segment")
                    session.run("""
                        CREATE (l:Line {
                            node_id: $node_id,
                            pid_id: $pid_id,
                            startX: $startX,
                            startY: $startY,
                            endX: $endX,
                            endY: $endY
                        })
                    """,
                        node_id=node_id,
                        pid_id=pid_id,
                        startX=segment.startX if segment else 0,
                        startY=segment.startY if segment else 0,
                        endX=segment.endX if segment else 0,
                        endY=segment.endY if segment else 0
                    )
                    stats["lines"] += 1
            
            # Create edges
            for source, target in graph.edges():
                session.run("""
                    MATCH (a {node_id: $source, pid_id: $pid_id})
                    MATCH (b {node_id: $target, pid_id: $pid_id})
                    CREATE (a)-[:CONNECTED_TO]->(b)
                """,
                    source=source,
                    target=target,
                    pid_id=pid_id
                )
                stats["edges"] += 1
        
        return stats
    
    def persist_assets(self,
                       assets: List[Any],
                       pid_id: str,
                       clear_existing: bool = True) -> Dict[str, int]:
        """
        Persist assets and their connections to Neo4j.
        
        Args:
            assets: List of Asset objects
            pid_id: P&ID identifier
            clear_existing: Clear existing data for this P&ID
            
        Returns:
            Statistics dictionary
        """
        if clear_existing:
            self.clear_pid(pid_id)
        
        stats = {"assets": 0, "connections": 0}
        
        with self.driver.session(database=self.database) as session:
            # Create asset nodes
            for asset in assets:
                session.run("""
                    CREATE (a:Asset {
                        asset_id: $asset_id,
                        pid_id: $pid_id,
                        label: $label,
                        tag: $tag,
                        topX: $topX,
                        topY: $topY,
                        bottomX: $bottomX,
                        bottomY: $bottomY
                    })
                """,
                    asset_id=asset.id,
                    pid_id=pid_id,
                    label=asset.label,
                    tag=asset.text_associated,
                    topX=asset.bbox.topX,
                    topY=asset.bbox.topY,
                    bottomX=asset.bbox.bottomX,
                    bottomY=asset.bbox.bottomY
                )
                stats["assets"] += 1
            
            # Create connections
            for asset in assets:
                for conn in asset.connections:
                    session.run("""
                        MATCH (a:Asset {asset_id: $source_id, pid_id: $pid_id})
                        MATCH (b:Asset {asset_id: $target_id, pid_id: $pid_id})
                        CREATE (a)-[:CONNECTED_TO {flow: $flow}]->(b)
                    """,
                        source_id=asset.id,
                        target_id=conn.target_id,
                        flow=conn.flow_direction.value,
                        pid_id=pid_id
                    )
                    stats["connections"] += 1
        
        return stats
    
    def query_connected(self,
                        asset_id: int,
                        pid_id: str,
                        max_hops: int = 3) -> List[Dict]:
        """
        Query assets connected to a given asset.
        
        Args:
            asset_id: Starting asset ID
            pid_id: P&ID identifier
            max_hops: Maximum traversal depth
            
        Returns:
            List of connected asset dictionaries
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(f"""
                MATCH (a:Asset {{asset_id: $asset_id, pid_id: $pid_id}})
                MATCH (a)-[:CONNECTED_TO*1..{max_hops}]-(b:Asset)
                RETURN DISTINCT b.asset_id as id, b.label as label, b.tag as tag
            """,
                asset_id=asset_id,
                pid_id=pid_id
            )
            
            return [dict(record) for record in result]
    
    def get_stats(self, pid_id: str = None) -> Dict[str, int]:
        """
        Get statistics for the graph database.
        
        Args:
            pid_id: Optional P&ID filter
            
        Returns:
            Statistics dictionary
        """
        stats = {}
        
        with self.driver.session(database=self.database) as session:
            if pid_id:
                symbols = session.run(
                    "MATCH (s:Symbol {pid_id: $pid_id}) RETURN count(s) as c",
                    pid_id=pid_id
                ).single()["c"]
                
                lines = session.run(
                    "MATCH (l:Line {pid_id: $pid_id}) RETURN count(l) as c",
                    pid_id=pid_id
                ).single()["c"]
                
                assets = session.run(
                    "MATCH (a:Asset {pid_id: $pid_id}) RETURN count(a) as c",
                    pid_id=pid_id
                ).single()["c"]
                
                edges = session.run(
                    "MATCH ({pid_id: $pid_id})-[r]-() RETURN count(r)/2 as c",
                    pid_id=pid_id
                ).single()["c"]
            else:
                symbols = session.run(
                    "MATCH (s:Symbol) RETURN count(s) as c"
                ).single()["c"]
                
                lines = session.run(
                    "MATCH (l:Line) RETURN count(l) as c"
                ).single()["c"]
                
                assets = session.run(
                    "MATCH (a:Asset) RETURN count(a) as c"
                ).single()["c"]
                
                edges = session.run(
                    "MATCH ()-[r]->() RETURN count(r) as c"
                ).single()["c"]
            
            stats["symbols"] = symbols
            stats["lines"] = lines
            stats["assets"] = assets
            stats["edges"] = edges
        
        return stats
    
    def close(self):
        """Close the Neo4j driver connection."""
        if self._driver:
            self._driver.close()
            self._driver = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

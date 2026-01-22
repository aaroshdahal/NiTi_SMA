SetFactory("OpenCASCADE");

// --- Physical size ---
Lphys = 4.41600e-7;
N  = 32;

// --- View/working scale (make geometry ~O(1) for easy viewing) ---
S  = 1e6;          // 1e6 => meters -> microns for viewing
L  = Lphys * S;
h  = L / N;

Box(1) = {0, 0, 0,  L, L, L};

Physical Volume("all") = {1};
Physical Surface("outer") = {1,2,3,4,5,6};

// Structured hex mesh
Transfinite Curve{:} = N + 1;
Transfinite Surface{:};
Transfinite Volume{1};
Recombine Surface{:};
Recombine Volume{1};

Mesh.MeshSizeMin = h;
Mesh.MeshSizeMax = h;
Mesh.ElementOrder = 1;
Mesh 3;

// Scale coordinates back down *when saving the mesh*
Mesh.ScalingFactor = 1.0 / S;   // scales saved mesh coords :contentReference[oaicite:1]{index=1}
Mesh.MshFileVersion = 2.0;

Save "niti_cube.msh";

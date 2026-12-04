# analytical

cd build/examples/encode/analytical

# 2d psinc 1
./analytical --adaptive 1 -d 3 -m 2 -q 2 -p 1 -i psinc1 -v 10 -n 80 -e 1e-2
./analytical --adaptive 1 -d 3 -m 2 -q 3 -p 1 -i psinc1 -v 10 -n 80 -e 1e-2

# 2d psinc 2
./analytical --adaptive 1 -d 3 -m 2 -q 2 -p 1 -i psinc2 -v 10 -n 80 -e 1e-2
./analytical --adaptive 1 -d 3 -m 2 -q 3 -p 1 -i psinc2 -v 10 -n 80 -e 1e-2

# 2d psinc 3
./analytical --adaptive 1 -d 3 -m 2 -q 2 -p 1 -i psinc3 -v 10 -n 80 -e 1e-2
./analytical --adaptive 1 -d 3 -m 2 -q 3 -p 1 -i psinc3 -v 10 -n 80 -e 1e-2

# 2d psinc 4
./analytical --adaptive 1 -d 3 -m 2 -q 2 -p 1 -i psinc4 -v 10 -n 80 -e 1e-2
./analytical --adaptive 1 -d 3 -m 2 -q 3 -p 1 -i psinc4 -v 10 -n 80 -e 1e-2

# 3d psinc 4
./analytical --adaptive 1 -d 4 -m 3 -q 2 -p 1 -i psinc4 -v 10 -n 80 -e 1e-2
./analytical --adaptive 1 -d 4 -m 3 -q 3 -p 1 -i psinc4 -v 10 -n 80 -e 1e-2

# gridded

cd build/examples/encode/gridded

# 2d S3D
./gridded_2d --adaptive 1 -d 3 -q 2 -p 1 -i s3d_2d_slice -v 20 -e 1e-2 -f /Users/tpeterka/datasets/flame/6_small.xyz
./gridded_2d --adaptive 1 -d 3 -q 3 -p 1 -i s3d_2d_slice -v 20 -e 1e-2 -f /Users/tpeterka/datasets/flame/6_small.xyz

# 3d S3D (long run time, 10-20 minutes)
./gridded_3d --adaptive 1 -d 4 -q 2 -p 1 -i s3d_3d_subset -v 20 -e 1e-2 -f /Users/tpeterka/datasets/flame/6_small.xyz
./gridded_3d --adaptive 1 -d 4 -q 3 -p 1 -i s3d_3d_subset -v 20 -e 1e-2 -f /Users/tpeterka/datasets/flame/6_small.xyz




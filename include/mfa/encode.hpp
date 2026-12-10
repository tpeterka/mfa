//--------------------------------------------------------------
// encoder object
//
// Tom Peterka
// Argonne National Laboratory
// tpeterka@mcs.anl.gov
//--------------------------------------------------------------

#ifndef _ENCODE_HPP
#define _ENCODE_HPP

#include    <mfa/mfa_data.hpp>
#include    <mfa/mfa.hpp>
#include    <mfa/decode.hpp>
#include    <mfa/new_knots.hpp>

#include    <algorithm>
#include    <map>
#include    <set>

// temporary utilities for testing
#include    <ctime>
#include    <chrono>
#include    <mpi.h>     // for MPI_Wtime() only

#ifndef      MFA_NO_WEIGHTS
#include    "coin/ClpSimplex.hpp"
#include    "coin/ClpInterior.hpp"
#endif

template <typename T>                                       // float or double
class NewKnots;

template <typename T>                                       // float or double
struct MFA;

namespace mfa
{
    template <typename T>                                   // float or double
    class Encoder
    {
        enum class ConsType
        {
            MFA_NO_CONSTRAINT,
            MFA_LEFT_ONLY_CONSTRAINT,
            MFA_RIGHT_ONLY_CONSTRAINT,
            MFA_BOTH_CONSTRAINT
        };

    private:

        template <typename>
        friend class NewKnots;

        MFA_Data<T>&        mfa_data;                       // the mfa data model
        int                 dom_dim;                        // domain dimension of mfa_data
        int                 verbose;                        // output level
        const PointSet<T>&  input;                          // input points
        size_t              max_num_curves;                 // max num. curves per dimension to check in curve version

#if defined(MFA_OVERLAYS) && defined(MFA_CACHE_FREE)

        // work reused across the curves of one dimension of one separable local tensor solve
        // entries are reused only when their inputs are identical (see MFA_CACHE_FREE in mfa.hpp)
        struct FreeCurveCache
        {
            // columns of the free basis functions (before normalization)
            size_t                                      start = 0;      // first input point index of the cached columns
            MatrixX<T>                                  Ncols;          // cached columns
            vector<vector<KnotIdx>>                     col_knot_idxs;  // local knot indices of each cached column
            vector<bool>                                col_valid;      // whether each cached column is valid

            // 1-d sums of the free basis functions in a higher dim k, key: (k, anchor with anchor[k] = 0, param(k))
            std::map<std::pair<vector<KnotIdx>, T>, T>  sum_memo;

            // local knot vectors of all control points in dim k, key: (anchor with anchor[k] = 0, k), (MFA_CACHE_FREE_KNOTS)
            // value: nctrl_pts(k) consecutive local knot vectors of p(k) + 2 knots each
            std::map<vector<KnotIdx>, vector<T>>        knots_memo;

            // MFA_CACHE_FREE_CURVE: local knot vectors of all control points in the current dim, for the curve's anchors in
            // the other dims, key: (anchor with anchor[dim] = 0)
            // value: nctrl_pts(dim) consecutive local knot index vectors and knot value vectors of p(dim) + 2 knots each
            std::map<vector<KnotIdx>, std::pair<vector<KnotIdx>, vector<T>>>    col_knots_memo;

            // MFA_CACHE_FREE_CURVE: 1-d sums in a higher dim k of the free basis functions for all columns of a curve,
            // key: (anchor with anchor[dim] = anchor[k] = 0, k appended), param(k)), value: nctrl_pts(dim) sums
            std::map<std::pair<vector<KnotIdx>, T>, vector<T>>                  curve_sum_memo;

            // MFA_CACHE_FREE_CURVE: local knot vectors in a higher dim k of all control points of the tensor in dim k,
            // for every column in the current dim, key: (anchor with anchor[dim] = anchor[k] = 0, k appended)
            // value: for column i, control point j, knot n: entry (i * nctrl_pts(k) + j) * (p(k) + 2) + n
            std::map<vector<KnotIdx>, vector<T>>                                cross_knots_memo;

            // MFA_CACHE_FREE_CURVE: anchors of the control points in the current dim (depend only on the tensor and dim)
            vector<KnotIdx>                                                     col_anchors;

            // factorization of Nfree^T Nfree
            bool                                        ldlt_valid = false;
            MatrixX<T>                                  N_last;         // Nfree of the cached factorization
            Eigen::LDLT<MatrixX<T>>                     ldlt;

            void reset()
            {
                start       = 0;
                Ncols.resize(0, 0);
                col_knot_idxs.clear();
                col_valid.clear();
                sum_memo.clear();
                knots_memo.clear();
                col_knots_memo.clear();
                curve_sum_memo.clear();
                cross_knots_memo.clear();
                col_anchors.clear();
                ldlt_valid  = false;
                N_last.resize(0, 0);
            }
        };

        FreeCurveCache      free_cache;                     // cache for the current separable local solve
        FreeCurveCache*     cur_free_cache = NULL;          // set only while EncodeTensorLocalSeparable (overlays) is running

#endif

    public:

        Encoder(MFA_Data<T>&        mfa_data_,              // MFA data model
                const PointSet<T>&  input_,                 // input points
                int                 verbose_) :             // debug level
            mfa_data(mfa_data_),
            dom_dim(mfa_data.dom_dim),
            verbose(verbose_),
            input(input_),
            max_num_curves(1.0e5)                           // max num. curves to check in one dimension of curve version
        { }

        ~Encoder() {}

        void Encode(const VectorXi& nctrl_pts,              // number of control points in each dim.
            MatrixX<T>&     ctrl_pts,                       // (output) control points
            VectorX<T>&     weights,                        // (output) weights
            bool            weighted = true)                // solve for and use weights
        {
            if (weighted)
            {
                encodeNURBS(nctrl_pts, ctrl_pts, weights, true);
            }
            else
            {
                encodeBSpline(nctrl_pts, ctrl_pts);
            }
        }

        // approximate a NURBS hypervolume of arbitrary dimension for a given input data set
        // n-d version of algorithm 9.7, Piegl & Tiller (P&T) p. 422
        // output control points can be specified by caller, does not have to be those in the tmesh
        // the output ctrl_pts are resized by this function;  caller need not resize them
        void encodeNURBS(const VectorXi& nctrl_pts,              // number of control points in each dim.
                    MatrixX<T>&     ctrl_pts,               // (output) control points
                    VectorX<T>&     weights,                // (output) weights
                    bool            weighted = true)        // solve for and use weights
        {
            // check quantities
            if (mfa_data.p.size() != input.ndom_pts().size())
            {
                fmt::print(stderr, "ERROR: Encode() size of p must equal size of ndom_pts\n");
                fmt::print(stderr, "       p.size()={}, ndom_pts.size()={}\n", mfa_data.p.size(), input.ndom_pts().size());
                exit(1);
            }
            for (size_t i = 0; i < mfa_data.p.size(); i++)
            {
                if (nctrl_pts(i) <= mfa_data.p(i))
                {
                    fmt::print(stderr, "ERROR: Encode() number of control points must be at least p + 1 for dimension {}\n", i);
                    fmt::print(stderr, "       nctrl_pts({})={}, p({})={}\n", i, nctrl_pts(i), i, mfa_data.p(i));
                    exit(1);
                }
                if (nctrl_pts(i) > input.ndom_pts(i))
                {
                    fmt::print(stderr, "WARNING: Encode() number of control points exceeds number of input data points in dimension {}.\n", i);
                    fmt::print(stderr, "         nctrl_pts({})={}, ndom_pts({})={}\n", i, nctrl_pts(i), i, input.ndom_pts(i));
                }
            }

            int      ndims  = input.ndom_pts().size();          // number of domain dimensions
            size_t   cs     = 1;                            // stride for input points in curve in cur. dim
            int      pt_dim = mfa_data.max_dim - mfa_data.min_dim + 1;// control point dimensonality
            // resize matrices in case number of control points changed
            ctrl_pts.resize(nctrl_pts.prod(), pt_dim);
            weights.resize(ctrl_pts.rows());

            // resize basis function matrices and initialize to 0; will only fill nonzeros later
            vector<MatrixX<T>> N(dom_dim);
            for (auto k = 0; k < dom_dim; k++)
                N[k] = MatrixX<T>::Zero(input.ndom_pts(k), nctrl_pts(k));

            // 2 buffers of temporary control points
            // double buffer needed to write output curves of current dim without changing its input pts
            // temporary control points need to begin with size as many as the input domain points
            // except for the first dimension, which can be the correct number of control points
            // because the input domain points are converted to control points one dimension at a time
            // TODO: need to find a more space-efficient way
            size_t tot_ntemp_ctrl = 1;
            for (size_t k = 0; k < ndims; k++)
                tot_ntemp_ctrl *= (k == 0 ? nctrl_pts(k) : input.ndom_pts(k));
            MatrixX<T> temp_ctrl0 = MatrixX<T>::Zero(tot_ntemp_ctrl, pt_dim);
            MatrixX<T> temp_ctrl1 = MatrixX<T>::Zero(tot_ntemp_ctrl, pt_dim);

            VectorXi ntemp_ctrl = input.ndom_pts();     // current num of temp control pts in each dim

            for (size_t k = 0; k < ndims; k++)      // for all domain dimensions
            {
                // number of curves in this dimension
                size_t ncurves;
                ncurves = 1;
                for (int i = 0; i < ndims; i++)
                {
                    if (i < k)
                        ncurves *= nctrl_pts(i);
                    else if (i > k)
                        ncurves *= input.ndom_pts(i);
                    // NB: current dimension contributes no curves, hence no i == k case
                }

                // compute local version of co
                vector<size_t> co(ncurves);                     // starting curve points in current dim.
                vector<size_t> to(ncurves);                     // starting control points in current dim.
                co[0]      = 0;
                to[0]      = 0;
                size_t coo = 0;                                 // co at start of contiguous sequence
                size_t too = 0;                                 // to at start of contiguous sequence

                // TODO: allocate P and R once for all curves in an EncodeInfo struct similar to DecodeInfo
                for (auto j = 1; j < ncurves; j++)
                {
                    if (j % cs)
                    {
                        co[j] = co[j - 1] + 1;
                        to[j] = to[j - 1] + 1;
                    }
                    else
                    {
                        co[j] = coo + cs * ntemp_ctrl(k);
                        coo   = co[j];
                        to[j] = too + cs * nctrl_pts(k);
                        too   = to[j];
                    }
                }

                // N is a matrix of m (# input points) x n (# control points) basis function coefficients
                //  _                              _
                // |  N_0(u[0])   ... N_n-1(u[0])   |
                // |     ...      ...      ...      |
                // |  N_0(u[m-1]) ... N_n-1(u[m-1]) |
                //  -                              -
                // TODO: N is going to be very sparse when it is large: switch to sparse representation
                // N has semibandwidth < p  nonzero entries across diagonal

                for (int i = 0; i < N[k].rows(); i++)
                {
                    int span = mfa_data.tmesh.FindSpan(k, input.params->param_grid[k][i], nctrl_pts(k));

#if defined(MFA_TMESH) || defined(MFA_OVERLAYS)     // tmesh or overlays version
                    mfa_data.BasisFuns(k, input.params->param_grid[k][i], span, N[k], i);
#else               // original version for one tensor product
                    mfa_data.OrigBasisFuns(k, input.params->param_grid[k][i], span, N[k], i);
#endif
                }

                // debug
//                 fmt::print(stderr, "N[{}]:\n {}\n", k, N[k]);

                // TODO: NtN is going to be very sparse when it is large: switch to sparse representation
                // NtN has semibandwidth < p + 1 nonzero entries across diagonal
                MatrixX<T> NtN  = N[k].transpose() * N[k];

                // debug
//                 fmt::print(stderr, "N[k]:\n{}\n", print_mat(N[k]));
//                 fmt::print(stderr, "NtN:\n{}\n", print_mat(NtN));

#ifdef MFA_TBB  // TBB version
                static affinity_partitioner ap;
                parallel_for (blocked_range<size_t>(0, ncurves), [&] (blocked_range<size_t>& r)
                {
                    for (auto j = r.begin(); j < r.end(); j++)        // for all the curves in this dimension
                    {
                        // debug
                        // fprintf(stderr, "j=%ld curve\n", j);

                        // R is the right hand side needed for solving NtN * P = R
                        MatrixX<T> R(N[k].cols(), pt_dim);
                        // P are the unknown control points and the solution to NtN * P = R
                        // NtN is positive definite -> do not need pivoting
                        // TODO: use a common representation for P and ctrl_pts to avoid copying
                        MatrixX<T> P(N[k].cols(), pt_dim);
                        // compute the one curve of control points
                        CtrlCurve(N[k], NtN, R, P, k, co[j], cs, to[j], temp_ctrl0, temp_ctrl1, -1, ctrl_pts, weights, weighted);
                    }   // curves in this dimension
                }, ap);

#endif              // end TBB version

#if defined(MFA_SERIAL) || defined(MFA_KOKKOS)
                // R is the right hand side needed for solving NtN * P = R
                MatrixX<T> R(N[k].cols(), pt_dim);

                // P are the unknown control points and the solution to NtN * P = R
                // NtN is positive definite -> do not need pivoting
                // TODO: use a common representation for P and ctrl_pts to avoid copying
                MatrixX<T> P(N[k].cols(), pt_dim);

                // encode curves in this dimension
                for (size_t j = 0; j < ncurves; j++)
                {
                    // print progress
                    if (verbose >= 2)
                    {
                        if (j > 0 && j > 100 && j % (ncurves / 100) == 0)
                            fmt::print(stderr, "\r dimension {}: {}% encoded ({} out of {} curves)",
                                    k, (T)j / (T)ncurves * 100, j, ncurves);
                    }

                    // compute the one curve of control points
                    CtrlCurve(N[k], NtN, R, P, k, co[j], cs, to[j], temp_ctrl0, temp_ctrl1, j, ctrl_pts, weights, weighted);
                }

#endif          // end serial version

                // adjust offsets and strides for next dimension
                ntemp_ctrl(k) = nctrl_pts(k);
                cs *= ntemp_ctrl(k);

                // print progress
                if (verbose >= 2)
                    fmt::print(stderr, "\r dimension {}: 100% encoded                                       \n", k);
            }  // domain dimensions

            // debug
//             fmt::print(stderr, "Encode() ctrl_pts:\n{}\n", print_mat(ctrl_pts));
//             fmt::print(stderr, "Encode() weights:\n{}\n", print_vec(weights));
        }

        void encodeBSpline(
            const VectorXi& nctrl_pts,                          // number of control points in each dim.
            MatrixX<T>&     ctrl_pts)                           // (output) control points)
        {
            // check quantities
            if (mfa_data.p.size() != input.ndom_pts().size())
            {
                fmt::print(stderr, "Error: encodeBSpline() size of p must equal size of ndom_pts\n");
                fmt::print(stderr, "       p.size()={}, ndom_pts.size()={}\n", mfa_data.p.size(), input.ndom_pts().size());
                exit(1);
            }
            for (size_t i = 0; i < mfa_data.p.size(); i++)
            {
                if (nctrl_pts(i) <= mfa_data.p(i))
                {
                    fmt::print(stderr, "ERROR: encodeBSpline() number of control points must be at least p + 1 for dimension {}\n", i);
                    fmt::print(stderr, "       nctrl_pts({})={}, p({})={}\n", i, nctrl_pts(i), i, mfa_data.p(i));
                    exit(1);
                }
                if (nctrl_pts(i) > input.ndom_pts(i))
                {
                    fmt::print(stderr, "WARNING: encodeBSpline() number of control points exceeds number of input data points in dimension {}.\n", i);
                    fmt::print(stderr, "         nctrl_pts({})={}, ndom_pts({})={}\n", i, nctrl_pts(i), i, input.ndom_pts(i));
                }
            }

            int      pt_dim = mfa_data.dim();               // control point dimensonality

            // resize matrices in case number of control points changed
            ctrl_pts.resize(nctrl_pts.prod(), pt_dim);

            // resize basis function matrices and initialize to 0; will only fill nonzeros later
            vector<MatrixX<T>> N(dom_dim);
            for (auto k = 0; k < dom_dim; k++)
                N[k] = MatrixX<T>::Zero(input.ndom_pts(k), nctrl_pts(k));

            // 2 buffers of temporary control points
            // double buffer needed to write output curves of current dim without changing its input pts
            // temporary control points need to begin with size as many as the input domain points
            // except for the first dimension, which can be the correct number of control points
            // because the input domain points are converted to control points one dimension at a time
            // TODO: need to find a more space-efficient way
            size_t tot_ntemp_ctrl = 1;
            for (size_t k = 0; k < dom_dim; k++)
                tot_ntemp_ctrl *= (k == 0 ? nctrl_pts(k) : input.ndom_pts(k));
            MatrixX<T> temp_ctrl0 = input.domain.middleCols(mfa_data.min_dim, mfa_data.dim());
            MatrixX<T> temp_ctrl1 = MatrixX<T>::Zero(tot_ntemp_ctrl, pt_dim);

            // Define sizes of volumes before and after encoding each dimension
            VectorXi    inputSize = input.ndom_pts();
            VectorXi    outputSize = input.ndom_pts();

            // Encode each dimension independently (separably)
            for (size_t k = 0; k < dom_dim; k++)
            {
                // Update volume sizes
                inputSize = outputSize;
                outputSize(k) = nctrl_pts(k);

                // Iterators for each volume
                VolIterator inputVolumeIter(inputSize);
                VolIterator outputVolumeIter(outputSize);

                // number of curves in this dimension
                int ncurves = inputSize.prod() / inputSize(k);

                // N is a matrix of m (# input points) x n (# control points) basis function coefficients
                //  _                              _
                // |  N_0(u[0])   ... N_n-1(u[0])   |
                // |     ...      ...      ...      |
                // |  N_0(u[m-1]) ... N_n-1(u[m-1]) |
                //  -                              -
                // TODO: N is going to be very sparse when it is large: switch to sparse representation
                // N has semibandwidth < p  nonzero entries across diagonal
                for (int i = 0; i < N[k].rows(); i++)
                {
                    int span = mfa_data.tmesh.FindSpan(k, input.params->param_grid[k][i], nctrl_pts(k));

#if defined(MFA_TMESH) || defined(MFA_OVERLAYS)     // tmesh or overlays version
                    mfa_data.BasisFuns(k, input.params->param_grid[k][i], span, N[k], i);
#else               // original version for one tensor product
                    mfa_data.OrigBasisFuns(k, input.params->param_grid[k][i], span, N[k], i);
#endif
                }

                // Compute system matrix
                MatrixX<T> NtN  = N[k].transpose() * N[k];
                Eigen::LLT<MatrixX<T>> ntnLLT(NtN);

#ifdef MFA_TBB  // TBB version
                enumerable_thread_specific<SliceIterator> inputSliceIter(inputVolumeIter, k);
                enumerable_thread_specific<SliceIterator> outputSliceIter(outputVolumeIter, k);
                static affinity_partitioner ap;
                parallel_for (blocked_range<size_t>(0, ncurves), [&] (blocked_range<size_t>& r)
                {
                    // R is the right hand side needed for solving NtN * P = Nt*R
                    // P are the unknown control points and the solution to NtN * P = R
                    MatrixX<T> R(inputSize(k), pt_dim);
                    MatrixX<T> P(outputSize(k), pt_dim);

                    for (auto j = r.begin(); j < r.end(); j++)        // for all the curves in this dimension
                    {
                        inputSliceIter.local().seek(j);
                        outputSliceIter.local().seek(j);
                        CurveIterator   inputCurveIter(inputSliceIter.local());       // one curve of the input points in the current dim
                        CurveIterator   outputCurveIter(outputSliceIter.local());      // one curve of the output points in the current dim

                        // compute the one curve of control points
                        ctrlCurveBSpline(inputCurveIter, R, temp_ctrl0, temp_ctrl1, N[k].transpose(), ntnLLT, P);

                        // Copy P to the intermediate volumes, temp_ctrl0 or temp_ctrl1
                        copyCtrl(outputCurveIter, P, temp_ctrl0, temp_ctrl1);

                        inputSliceIter.local().incr_iter();
                        outputSliceIter.local().incr_iter();
                    }   // curves in this dimension
                }, ap);

#endif              // end TBB version

#if defined(MFA_SERIAL) || defined(MFA_KOKKOS)
                // R is the right hand side needed for solving NtN * P = Nt*R
                MatrixX<T> R(inputSize(k), pt_dim);

                // P are the unknown control points and the solution to NtN * P = R
                MatrixX<T> P(outputSize(k), pt_dim);

                // encode curves in this dimension
                SliceIterator inputSliceIter(inputVolumeIter, k);
                SliceIterator outputSliceIter(outputVolumeIter, k);
                while (!inputSliceIter.done())
                {
                    // print progress
                    if (verbose >= 2)
                    {
                        int j = inputSliceIter.cur_iter();
                        if (j > 0 && j > 100 && j % (ncurves / 100) == 0)
                            fmt::print(stderr, "\r dimension {}: {:.0f}% encoded ({} out of {} curves)",
                                    k, (T)j / (T)ncurves * 100, j, ncurves);
                    }

                    // TODO: check if we can move this out of inner loop (may need to reset iterators inside loop)
                    CurveIterator   inputCurveIter(inputSliceIter);       // one curve of the input points in the current dim
                    CurveIterator   outputCurveIter(outputSliceIter);      // one curve of the output points in the current dim

                    // compute the one curve of control points
                    ctrlCurveBSpline(inputCurveIter, R, temp_ctrl0, temp_ctrl1, N[k].transpose(), ntnLLT, P);

                    // Copy P to the intermediate volumes, temp_ctrl0 or temp_ctrl1
                    copyCtrl(outputCurveIter, P, temp_ctrl0, temp_ctrl1);

                    inputSliceIter.incr_iter();
                    outputSliceIter.incr_iter();
                }

#endif          // end serial version

                // copy final result back to tensor product
                if (dom_dim % 2 == 0)
                    ctrl_pts = temp_ctrl0.block(0, 0, nctrl_pts.prod(), pt_dim);    // TODO: change to Q0.topRows(t.nctrl_pts.prod());
                else
                    ctrl_pts = temp_ctrl1.block(0, 0, nctrl_pts.prod(), pt_dim);

                // print progress
                if (verbose >= 2)
                    fmt::print(stderr, "\r dimension {}: 100% encoded                                       \n", k);
            }
        }

        void ConsMatrix(    TensorIdx               t_idx,
                            int                     deriv,
                            T                       c_target,
                            const SparseMatrixX<T>& N,
                            const SparseMatrixX<T>& Nt,
                            const VectorX<T>&       dom_mins,
                            const VectorX<T>&       dom_maxs,
                            SparseMatrixX<T>&       Ct)
        {
            clock_t fill_time = clock();
            if (verbose >= 2)
                fmt::print(stderr, "DEBUG: Adjusting matrix for regularization...\n");

            const int num_points = N.rows();
            const int num_ctrl = N.cols();
            const int num_cons = dom_dim * num_ctrl;
            const VectorX<T> extents = dom_maxs - dom_mins;

            if (Ct.rows() != num_ctrl || Ct.cols() != num_cons)
            {
                fmt::print(stderr, "ERROR: Incorrect matrix dimensions of Ct in ConsMatrix()\n");
                fmt::print(stderr, "       Ct is {} x {}, should be {} x {}\n", Ct.rows(), Ct.cols(), num_ctrl, num_cons);
                exit(1);
            }

            TensorProduct<T>& t = mfa_data.tmesh.tensor_prods[t_idx];
            VectorXi spans(dom_dim);

            vector<MatrixX<T>> B(dom_dim);
            for (int k = 0; k < dom_dim; k++)
            {
                B[k].resize(deriv+1, t.nctrl_pts(k));
            }

            int n_entries = (mfa_data.p.array() + 1).prod();
            Ct.reserve(VectorXi::Constant(Ct.cols(), n_entries));

            // Compute parameters for each derivative constraint
            // Compute basis functions and derivatives at each parameter
            vector<vector<T>> anchor_pts(dom_dim);
            for (int i = 0; i < dom_dim; i++) 
            {
                MatrixX<T> temp_ders(3, t.nctrl_pts(i)); // 3 rows stores up to 2nd deriv

                int pc = mfa_data.p(i);     // current p for this dimension

                anchor_pts[i].resize(t.nctrl_pts(i));
                anchor_pts[i][0] = 0;
                anchor_pts[i][t.nctrl_pts(i)-1] = 1.0;
                for (int j = 1; j < t.nctrl_pts(i) - 1; j++)
                {              
                    T low = mfa_data.tmesh.all_knots[i][j];
                    T high = mfa_data.tmesh.all_knots[i][j+pc+1];
                    T mid = (low + high) / 2;
                    int temp_span = 0;

                    // Find parameter for max value of basis function with binary search
                    temp_ders.setZero();
                    temp_span = mfa_data.tmesh.FindSpan(i, mid);
                    mfa_data.DerBasisFuns(i, mid, temp_span, 1, temp_ders);

                    // TODO speed up by using Newton's method instead.
                    //      Warning: Need to ensure convergence to the right vanishing derivative when using Newton's method (there are three per basis fxn)
                    while (temp_ders(1,j) < -0.01 || temp_ders(1,j) > 0.01)
                    {
                        if (temp_ders(1,j) > 0.01)    // if function is increasing, we are left of max value
                            low = mid;
                        else
                            high = mid;
                        mid = (low + high) / 2;

                        temp_span = mfa_data.tmesh.FindSpan(i, mid);
                        mfa_data.DerBasisFuns(i, mid, temp_span, 1, temp_ders);
                    }

                    anchor_pts[i][j] = mid;
                }
            }

            VectorXi ctrl_starts(dom_dim);                                 // subvolume ctrl pt indices in each dimension
            VectorXi nctrl_patch = mfa_data.p + VectorXi::Ones(dom_dim);   // number of nonzero basis functions at a given parameter, in each dimension

            // Loop through each parameter corresponding to derivative constraint
            VolIterator pt_it(t.nctrl_pts);
            while (!pt_it.done())
            {
                // Compute basis function values and derivatives at each anchor
                for (int k = 0; k < dom_dim; k++)
                {
                    T u = anchor_pts[k][pt_it.idx_dim(k)];
                    int p = mfa_data.p(k);
                    spans[k] = mfa_data.tmesh.FindSpan(k, u);
                    ctrl_starts(k) = spans[k] - p - t.knot_mins[k];

                    B[k].setZero();
                    mfa_data.DerBasisFuns(k, u, spans[k], deriv, B[k]);
                }

                // Compute constraints for each directional derivative
                for (int dk = 0; dk < dom_dim; dk++)
                {
                    VolIterator ctrl_vol_iter(nctrl_patch, ctrl_starts, t.nctrl_pts);
                    while (!ctrl_vol_iter.done())   // for each nonzero basis function at the location for the constraint
                    {
                        int ctrl_idx_full = ctrl_vol_iter.cur_iter_full();

                        T current_deriv = 1;
                        for (auto k = 0; k < dom_dim; k++) // compute tensor-product basis function
                        {
                            int idx = ctrl_vol_iter.idx_dim(k);

                            T mult = B[k]((k==dk) ? deriv : 0, idx);    // deriv if k==dk, otherwise normal basis function

                            if (k == dk)    // if this is a derivative, scale properly
                                mult /= pow(extents(k), deriv);

                            current_deriv *= mult;
                        }

                        Ct.insertBackUncompressed(ctrl_idx_full, pt_it.cur_iter() * dom_dim + dk) = current_deriv;

                        ctrl_vol_iter.incr_iter();
                    }
                }
                pt_it.incr_iter();
            }

            VectorX<T> reg_strengths(num_ctrl);

            // uniform_reg(t, N, Nt, Ct, reg_strengths, deriv, c_target);
            yeh_reg(t, N, Nt, Ct, reg_strengths, deriv, c_target);
            // vazquez_reg(t, N, Nt, Ct, reg_strengths, deriv, c_target);

            write_reg_strength(t, deriv, reg_strengths, anchor_pts);            

            fill_time = clock() - fill_time;
            if (verbose >= 2)
                fmt::print(stderr, "DEBUG: Regularization Total Time: {:.3f}s.\n", ((double)fill_time)/CLOCKS_PER_SEC);
        }

        void uniform_reg(TensorProduct<T>& t,
                            const SparseMatrixX<T>& N,
                            const SparseMatrixX<T>& Nt,
                            SparseMatrixX<T>& Ct,
                            VectorX<T>& reg_strengths,
                            int deriv,
                            T c_target)
        {
            reg_strengths = VectorX<T>::Ones(t.nctrl_pts.prod());
            reg_strengths = c_target*reg_strengths;

            Ct = c_target*Ct;

            return;
        }

        void yeh_reg(TensorProduct<T>& t,
                            const SparseMatrixX<T>& N,
                            const SparseMatrixX<T>& Nt,
                            SparseMatrixX<T>& Ct,
                            VectorX<T>& reg_strengths,
                            int deriv,
                            T c_target)
        {
#if 0 // OLD regularization technique (column-specific)
            // Compute regularization strengths
            SparseMatrixX<T> C(Ct.transpose());                             // create col-major transpose for fast column sums

            Eigen::DiagonalMatrix<T, Eigen::Dynamic> lambda(C.cols());      // regularization strengths
            for (int i = 0; i < C.cols(); i++)
            {
                T c_sum = N.col(i).sum();
                T c_add = (c_sum < c_target) ? c_target - c_sum : 0;
                if (deriv > 1)
                {
                    lambda.diagonal()(i) = c_add / C.col(i).cwiseAbs().sum();
                }
                else    
                {
                    // For 1st deriv constraints, only use when there are no value constraints
                    if (c_sum == 0)
                        lambda.diagonal()(i) = c_add / C.col(i).cwiseAbs().sum();
                    else
                        lambda.diagonal()(i) = 0;
                }

                reg_strengths(i) = lambda.diagonal()(i);
            }

            // Scale the constraint matrix Ct by the regularization strengths
            // Each row of Ct (col of C) is multiplied by a diagonal entry of lambda
            Ct = lambda * Ct;

#else // NEW regularization technique (row-specific)
            // Compute regularization strengths
            SparseMatrixX<T> C(Ct.transpose());                             // create col-major transpose for fast column sums
            Eigen::DiagonalMatrix<T, Eigen::Dynamic> lambda(C.rows());       // NEW test case
            T str = 0;
            for (int i = 0; i < C.cols(); i++)
            { 
                T n_sum = N.col(i).sum();
                T c_sum = C.col(i).cwiseAbs().sum();
                if (deriv == 1 && n_sum > 0)
                    str = 0;
                else
                    str = max((c_target - n_sum)/c_sum, (T)0);

                reg_strengths(i) = str; // nb. for debug below only

                for (int k = 0; k < dom_dim; k++)
                {
                    lambda.diagonal()(dom_dim*i + k) = str;
                }
            }

            // Scale the constraint matrix Ct by the regularization strengths
            // Each col of Ct (row of C) is multiplied by a diagonal entry of lambda
            Ct = Ct*lambda;
#endif

            return;
        }

        void vazquez_reg(TensorProduct<T>& t,
                            const SparseMatrixX<T>& N,
                            const SparseMatrixX<T>& Nt,
                            SparseMatrixX<T>& Ct,
                            VectorX<T>& reg_strengths,
                            int deriv,
                            T c_target) // should always be =2 for vazquez's method
        {
            if (deriv != 2)
            {
                fmt::print(stderr, "ERROR: deriv order not equal to 2 in Encoder::vazquez_reg()\nExiting.\n");
                exit(0);
            }

            T str = 0;
            int lid = 0;
            VectorXi ijk(dom_dim);
            VectorXi ijk_r(dom_dim);
            GridInfo g;
            g.init(dom_dim, t.nctrl_pts);

            SparseMatrixX<T> NtN = Nt * Nt.transpose();

            int* op = NtN.outerIndexPtr();
            int* ip = NtN.innerIndexPtr();
            T*   vp = NtN.valuePtr();
            int oi = 0, ii = 0;
            T val = 0;


            Eigen::DiagonalMatrix<T, Eigen::Dynamic> lambda(Ct.cols());

            for (int j = 0; j < t.nctrl_pts.prod(); j++) // loop thru cols of NtN
            {
                T sum0 = 0, sum1 = 0;
                // oo = op[j];

                g.idx2ijk(j, ijk_r); // ijk coords of basis functions for col j
                
                VolIterator pt_it(t.nctrl_pts);
                while (!pt_it.done())
                {
                    lid = pt_it.cur_iter();
                    ijk = pt_it.idx_dim();


                    if ((ijk_r-ijk)(0) % 2 == 1) // if x offset between basis funs is odd
                    {
                        sum0 -= NtN.coeff(lid, j);
                    }
                    else
                    {
                        sum0 += NtN.coeff(lid, j);
                    }

                    if ((ijk_r-ijk)(1) % 2 == 1) // if y offset between basis funs is odd
                    {
                        sum1 -= NtN.coeff(lid, j);
                    }
                    else
                    {
                        sum1 += NtN.coeff(lid, j);
                    }

                    pt_it.incr_iter();
                }
                // fmt::print(stderr, "TRACE: VazSum0: {}\n", sum0);
                // fmt::print(stderr, "TRACE: VazSum1: {}\n", sum1);

                str = c_target * max(0.0, max(.11111 - abs(sum0), .11111 - abs(sum1)));
                reg_strengths(j) = str;
                for (int k = 0; k < dom_dim; k++)
                {
                    lambda.diagonal()(dom_dim*j + k) = str;
                }
            }
            
            Ct = Ct*lambda;     // right multiply for vazquez method

            return;
        }

        void write_reg_strength(TensorProduct<T>& t,
                                int deriv, 
                                VectorX<T>& reg_strengths, 
                                vector<vector<T>>& anchor_pts)
        {
            // DEBUG: Export the regularization strength and position for each term
            ofstream reg_st_out;
            string reg_st_fname = "reg-strength-" + to_string(deriv) + ".txt";
            reg_st_out.open(reg_st_fname);

            VolIterator pt_it(t.nctrl_pts);
            while (!pt_it.done())
            {
                for (int i = 0; i < dom_dim; i++)
                {
                    int id = pt_it.idx_dim(i);
                    reg_st_out << anchor_pts[i][id] << " ";
                }
                reg_st_out << reg_strengths(pt_it.cur_iter()) << endl;

                pt_it.incr_iter();
            }
            reg_st_out.close();
        }

        // Assemble B-spline collocation matrix for a full tensor, using sparse matrices
        // Here we are filling Nt (transpose of N)
        // Nt is a matrix of n x m scalars that are the basis function coefficients
        //  _                                      _
        // |  N_0(u[0])     ...     N_0(u[m-1])     |
        // |     ...        ...      ...            |
        // |  N_n-1(u[0])   ...     N_n-1(u[m-1])   |
        //  -                                      -
        void CollMatrixUnified( TensorIdx           t_idx,    // index of tensor product containing input points and control points
                                // vector<size_t>&     start_idxs,
                                // vector<size_t>&     end_idxs,
                                SparseMatrixX<T>&   N, // (output) collocation matrix 
                                SparseMatrixX<T>&   Nt)  // (output) transpose of collocation matrix
        {
            TensorProduct<T>& t = mfa_data.tmesh.tensor_prods[t_idx];
            assert(Nt.rows() == t.nctrl_pts.prod());
            assert(Nt.cols() == input.npts);

            clock_t fill_time = clock();

            // resize matrices in case number of control points changed
            const int           pt_dim  = mfa_data.dim();        // dimensionality of current model
            t.ctrl_pts.resize(t.nctrl_pts.prod(), pt_dim);
            t.weights.resize(t.ctrl_pts.rows());

            // control point strides
            VectorXi cps = VectorXi::Ones(dom_dim); 
            for (int k = 1; k < dom_dim; k++)
            {
                cps(k) = cps(k-1) * t.nctrl_pts(k-1);
            }

            // Prep for evaluating basis functions
            VectorXi            q = mfa_data.p + VectorXi::Ones(dom_dim);  // order of basis funs
            BasisFunInfo<T>     bfi(q);                                             // buffers for basis fun evaluation
            vector<vector<T>>  lB(dom_dim);                               // stores value of basis funs
            for (int k = 0; k < dom_dim; k++)
            {
                lB[k].resize(q[k]);
            }

            VectorXi ctrl_starts(dom_dim);                                 // subvolume ctrl pt indices in each dimension
            VectorXi spans(dom_dim);                                       // current knot span in each dimension
            VectorXi nctrl_patch = mfa_data.p + VectorXi::Ones(dom_dim);   // number of nonzero basis functions at a given parameter, in each dimension

            // Reserve space in sparse matrix; don't forget to call makeCompressed() at end!
            int bf_per_pt = (mfa_data.p + VectorXi::Ones(dom_dim)).prod();       // nonzero basis functions per input point
            Nt.reserve(VectorXi::Constant(Nt.cols(), bf_per_pt));

            int         tot_nnzs = 0;
            vector<int> row_nnzs(Nt.rows(), 0);

            // Iterate thru every point in subvolume given by tensor
            VectorX<T> param(input.dom_dim);
            for (auto input_it = input.begin(), input_end = input.end(); input_it != input_end; ++input_it)
            {
                input_it.params(param);

                // Compute basis functions at input point
                for (auto k = 0; k < dom_dim; k++)
                {
                    int p   = mfa_data.p(k);
                    T   u   = param(k);

                    spans[k] = mfa_data.tmesh.FindSpan(k, u);

                    ctrl_starts(k) = spans[k] - p - t.knot_mins[k];

                    mfa_data.FastBasisFuns(k, u, spans[k], lB[k], bfi);
                }

                // Compute matrix value and insert into Nt
                VolIterator ctrl_vol_iter(nctrl_patch);
                while (!ctrl_vol_iter.done())
                {
                    int ctrl_idx_full = 0;
                    T coeff_prod = 1;
                    for (int k = 0; k < dom_dim; k++)
                    {
                        int idx = ctrl_vol_iter.idx_dim(k);
                        ctrl_idx_full += (idx + ctrl_starts(k)) * cps(k);
                        coeff_prod *= lB[k][idx];
                    }

                    // increment number of entries in this row (for use in constructing N)
                    row_nnzs[ctrl_idx_full]++;
                    tot_nnzs++;

                    Nt.insertBackUncompressed(ctrl_idx_full, input_it.idx()) = coeff_prod;  
                    // FRAGILE command; reserve() must be called prior, **with vector signature**
                    // entries must be inserted only once, and entries within a column must be inserted
                    // in order of increasing row index.
                    // This is an internal SparseMatrix command and no consistency checks are done.
                    // 
                    // Empirical testing indicates that insertBackUncompressed is faster than insert, which
                    // is faster than setFromTriplets(); however, space must be reserved/allocated properly ahead of time.
                    // setFromTriplets also requires a bit more memory, but is the most robust/user-friendly.

                    ctrl_vol_iter.incr_iter();
                }
            }

            Nt.makeCompressed();  // not necessary if using prune(), as prune always returns compressed form
            // Nt.prune(1,1e-5);  // remove entries less than a given value (and compress matrix)


            // this code block fills N as the transpose of Nt.
            // it is marginally faster than:
            //      N = Nt.transpose()
            {
                // Must do this after Nt is in compressed mode!
                N.reserve(row_nnzs);    // allocate innerIndexPtr and valuePtr to store each row. row_nnzs in num nnzs per row of Nt

                int* col_starts     = N.outerIndexPtr();
                int* row_ids        = N.innerIndexPtr();
                T*   tr_values      = N.valuePtr();
                int* col_inner_nnzs = N.innerNonZeroPtr();

                int* oip    = Nt.outerIndexPtr();  // oip has Nt.cols() + 1 entries
                int* iip    = Nt.innerIndexPtr();  // iip[oip[o]] is the row index of the first entry in the o^th column
                T*   values = Nt.valuePtr();   

                for (int o = 0; o < Nt.cols(); o++) // loop through columns of Nt (rows of N)
                {
                    for (int i = 0; i < oip[o+1] - oip[o]; i++) // loop through entries in column o of Nt
                    {
                        int row = o;                // row in N
                        int col = iip[oip[o]+i];    // col in N
                        row_ids[col_starts[col] + col_inner_nnzs[col]] = row;
                        tr_values[col_starts[col] + col_inner_nnzs[col]] = values[oip[o]+i];

                        // col_nnzs tracks how many entries we have inserted into each col buffer
                        // Since we loop through the rows of N in order, the row indices within
                        //     each col buffer are strictly increasing
                        col_inner_nnzs[col]++;
                    }
                }

                N.makeCompressed();
            }

            fill_time = clock() - fill_time;
            if (verbose >= 2)
                fmt::print(stderr, "DEBUG: Matrix Construction Time: {:.3f}s.\n", ((double)fill_time)/CLOCKS_PER_SEC);
        }

#ifdef MFA_TBB
        // Computes the product of two Eigen sparse matrices using TBB.  All matrices must be in column major format.
        void MatProdThreaded(   Eigen::SparseMatrix<T, Eigen::ColMajor>& lhs,
                                Eigen::SparseMatrix<T, Eigen::ColMajor>& rhs,
                                Eigen::SparseMatrix<T, Eigen::ColMajor>& res,
                                int reserveSizes )
        {
            using LhsInIt = typename Eigen::SparseMatrix<T, Eigen::ColMajor>::InnerIterator;
            using RhsInIt = typename Eigen::SparseMatrix<T, Eigen::ColMajor>::InnerIterator;

            int rows = lhs.innerSize();
            int cols = rhs.outerSize();

            res.setZero();
            res.reserve(VectorXi::Constant(rows, reserveSizes));

            // Internal SparseMatrix buffers
            int* outer_index = res.outerIndexPtr();
            int* inner_nnz = res.innerNonZeroPtr();
            auto& res_data = res.data();

            tbb::affinity_partitioner ap;
            parallel_for(blocked_range<size_t>(0, cols), [&](blocked_range<size_t>& r)
            {
                int j_begin = r.begin();
                int j_end = r.end();

                std::vector<char> mask(rows, 0);
                std::vector<T> values(rows, 0);

                // we compute each column of the result, one after the other
                for (int j=j_begin; j<j_end; ++j)
                {
                    for (RhsInIt rhsIt(rhs, j); rhsIt; ++rhsIt)
                    {
                        T y = rhsIt.value();
                        int k = rhsIt.index();
                        for (LhsInIt lhsIt(lhs, k); lhsIt; ++lhsIt)
                        {
                            int i = lhsIt.index();
                            T x = lhsIt.value();
                            if(mask[i] == 0)
                            {
                                mask[i] = 1;
                                values[i] = x * y;
                            }
                            else
                                values[i] += x * y;
                        }
                    }

                    // TODO: can loop over nonzeros only, but this involves sorted insertion, which may be slower
                    for(int i=0; i<rows; ++i)
                    {
                        if(mask[i] == 1)
                        {
                            mask[i] = 0;

                            // We never want this (slow) reallocation to happen. Always OVER-estimate reserveSizes (input variable)
                            if( inner_nnz[j] >= outer_index[j+1] - outer_index[j] )
                            {
                                fmt::print(stderr, "WARN: Reallocating memory in threaded matrix product. Did you reserve space properly?\n");
                                VectorXi extra_size = VectorXi::Zero(cols);
                                extra_size[j] = std::max<int>(2, inner_nnz[j]);
                                res.reserve(extra_size);  // NB: reserve() always adds to existing buffer
                            }

                            // Insert entry 
                            int p = outer_index[j] + inner_nnz[j];
                            res_data.index(p) = i;
                            res_data.value(p) = values[i];
                            inner_nnz[j]++;
                        }
                    }
                }

            }, ap );

            res.makeCompressed();
        }

#endif // MFA_TBB

        // Encodes ctrl points in each dimensions simultaneously
        // Necessary for encoding unstructured input data, where parameter values
        // corresponding to input do not lie on structured grid
        // 
        // TODO: Currently only valid for one tensor product. To extend to general
        // tmesh, need a way to compute the total number of input points in a given
        // tensor. At the moment, this is only possible with the domain_pts() 
        // method, which does not work for unstructured data
        void EncodeUnified( TensorIdx   t_idx,                      // tensor product being encoded
                            T           regularization=0,           // parameter to set smoothing of artifacts from non-uniform data
                            bool        reg1and2=false,
                            bool        weighted=true)                   // solve for and use weights 
        {
            if (verbose >= 2)
            {
                fmt::print(stderr, "DEBUG: Encoding dimensions all at once\n");
                fmt::print(stderr, "  => NOTE: Unified encode only valid for single tensor product!\n");
            }
            
            if (weighted)  // We want weighted encoding to be default behavior eventually. However, not currently implemented.
            {
                fmt::print(stderr, "ERROR: NURBS (nonuniform weights) are not implemented for unified-dimensional encoding!\n");
                exit(1);
            }

            // additional constraints
            // it turns out these don't change anything, leave set to 0
            int extra_cons = 0;

            const int pt_dim = mfa_data.max_dim - mfa_data.min_dim + 1;                           // control point dimensonality
            TensorProduct<T>& t = mfa_data.tmesh.tensor_prods[t_idx];

            // // TODO: REQUIRED for Tmesh
            // // Compute total number of points in tensor product
            // // Does not work for unstructured data yet, see note at top of function
            // int tot_dom_pts = 1;
            // vector<size_t> start_idxs(dom_dim);
            // vector<size_t> end_idxs(dom_dim);
            // mfa_data.tmesh.domain_pts(t_idx, input.params->param_grid, true, start_idxs, end_idxs);
            // for (int k=0; k < dom_dim; k++)
            //     tot_dom_pts *= end_idxs[k] - start_idxs[k] + 1;

            // Assemble collocation matrix
            SparseMatrixX<T> N(input.npts, t.nctrl_pts.prod());
            SparseMatrixX<T> Nt(t.nctrl_pts.prod(), input.npts);
            CollMatrixUnified(t_idx, /*start_idxs, end_idxs,*/ N, Nt);

            // Construct RHS of linear system
            MatrixX<T>  R(Nt.cols(), pt_dim);
            RHSUnified(Nt, R);

            if (regularization > 0)
            {
                if (verbose >= 2)
                    fmt::print(stderr, "DEBUG: Applying model regularization with strength r={}\n", regularization);

                int num_reg_conds = t.nctrl_pts.prod();
                SparseMatrixX<T> Ct(Nt.rows(), num_reg_conds * dom_dim);
                SparseMatrixX<T> Ct1(Nt.rows(), num_reg_conds * dom_dim);
                SparseMatrixX<T> Ct2(Nt.rows(), num_reg_conds * dom_dim);

                if (reg1and2)   // constrain 1st and 2nd derivs
                {
                    ConsMatrix(t_idx, 1, regularization, N, Nt, input.mins(), input.maxs(), Ct1);
                    ConsMatrix(t_idx, 2, regularization, N, Nt, input.mins(), input.maxs(), Ct2);

                    Ct.conservativeResize(Ct1.rows(), Ct1.cols() + Ct2.cols());
                    Ct.leftCols(Ct1.cols()) = Ct1;
                    Ct.rightCols(Ct2.cols()) = Ct2;
                    Ct.makeCompressed();
                }
                else            // constrain only 2nd derivs
                {
                    ConsMatrix(t_idx, 2, regularization, N, Nt, input.mins(), input.maxs(), Ct2);
                    Ct = Ct2;            // only C2 regularization
                }

                // Concatenate Ct to the right end of Nt
                Nt.conservativeResize(Nt.rows(), Nt.cols() + Ct.cols());
                Nt.rightCols(Ct.cols()) = Ct;
                Nt.makeCompressed();
            }

            // Set up linear system
            SparseMatrixX<T> Mat(Nt.rows(), Nt.rows()); // Mat will be the matrix on the LHS

#ifdef MFA_TBB  // TBB version
            Eigen::SparseMatrix<T, Eigen::ColMajor> NCol = Nt.transpose();

            int ntn_sparsity = (2*mfa_data.p + VectorXi::Ones(dom_dim)).prod();       // nonzero basis functions per input point
            MatProdThreaded(Nt, NCol, Mat, ntn_sparsity);
#else
            Mat = Nt * Nt.transpose();
#endif

            // Solve Linear System
            // Eigen::ConjugateGradient<SparseMatrixX<T>, Eigen::Lower|Eigen::Upper, Eigen::IncompleteLUT<T>>  solver;
            Eigen::ConjugateGradient<SparseMatrixX<T>, Eigen::Lower|Eigen::Upper>  solver;  // Default preconditioner is Jacobi

            // // Optional parameters for solver    
            solver.setTolerance(1e-8);
            // solver.preconditioner().setDroptol(0.001);
            // solver.preconditioner().setFillfactor(1);

            solver.compute(Mat);
            if (solver.info() != Eigen::Success) 
                fmt::print(stderr, "WARNING: Matrix decomposition failed in EncodeTensor\n");
            else if (verbose >= 2)
                fmt::print(stderr, "DEBUG: Sparse matrix factorization successful\n");

            t.ctrl_pts = solver.solve(R); 
            if (solver.info() != Eigen::Success)
            {
                fmt::print(stderr, "WARNING: Least-squares solve failed in EncodeTensor\n");
                fmt::print(stderr, "  error: {} (tolerance = {})\n", solver.error(), solver.tolerance());
                fmt::print(stderr, "  # iterations: {} (max iterations = {})\n", solver.iterations(), solver.maxIterations());
            }
            else if (verbose >= 2)
            {
                fmt::print(stderr, "DEBUG: Sparse matrix solve successful\n");
                fmt::print(stderr, "       # iterations: {}\n", solver.iterations());
            }
        }

#if defined(MFA_TMESH) || defined(MFA_OVERLAYS)

        // whether a curve of input points intersects a tensor product
        // only checks dimensions above the current dim
        // higher dims are for input point space, lower dims are in control point space
        // lower dims are guranteed to intersect already
        // NB: not general purpose because does not check all dims
        bool CurveIntersectsTensor(
                TensorIdx               t_idx,                          // index of current tensor
                int                     dim,                            // current dimension of curve
                const VectorXi&         nin_pts,                        // number of input points
                const VectorXi&         start_ijk)                      // i,j,k of start of input points
        {
            auto& t = mfa_data.tmesh.tensor_prods[t_idx];

            // ijk and param of point in the middle of the curve
            VectorXi mid_ijk = start_ijk;
            mid_ijk(dim) += nin_pts(dim) / 2;
            VectorX<T> mid_param(dom_dim);

            for (auto i = dim + 1; i < dom_dim; i++)           // only checks dimensions after current dim; earlier dims guranteed to intersect
            {
                mid_param(i) = input.params->param_grid[i][mid_ijk(i)];
                if (mid_param(i) < mfa_data.tmesh.all_knots[i][t.knot_mins[i]] || mid_param(i) > mfa_data.tmesh.all_knots[i][t.knot_maxs[i]])
                    return false;
            }

            return true;
        }

        // computes curve of free control points in one dimension
        // helper function for EncodeTensorLocalSeparable
        void ComputeCtrlPtCurve(
                CurveIterator&          in_curve_iter,                  // current curve
                TensorIdx               t_idx,                          // index of current tensor
                int                     dim,                            // current curve dimension
                MatrixX<T>&             R,                              // right hand side, allocated by caller
                MatrixX<T>&             Q,                              // first matrix of input points, allocated by caller
                MatrixX<T>&             Q1,                             // second matrix of input points, allocated by caller
                MatrixX<T>&             Nfree,                          // free basis functions, allocated by caller
                MatrixX<T>&             Ncons,                          // constraint basis functions, allocated by caller
                MatrixX<T>&             Pcons,                          // constraint control points, allocated by caller
                MatrixX<T>&             P,                              // (output) solution control points, allocated by caller
                ConsType                cons_type,                      // constraint type
                const VectorXi&         nin_pts,                        // number of input points
                const VectorXi&         start_ijk,                      // i,j,k of start of input points
                int                     ncons,                          // number of constraints
                double&                 free_time,                      // time to find free basis functions
                double&                 norm_time,                      // time to normalize basis functions
                double&                 solve_time)                     // time to solve the matrix
        {
            auto& t = mfa_data.tmesh.tensor_prods[t_idx];

            // copy one curve of input points to right hand side
            while (!in_curve_iter.done())
            {
                if (dim == 0)
                    R.row(in_curve_iter.cur_iter()) =
                        input.domain.block(in_curve_iter.ijk_idx(in_curve_iter.cur_ijk()), mfa_data.min_dim, 1, mfa_data.max_dim - mfa_data.min_dim + 1);
                else if (dim % 2 == 0)
                    R.row(in_curve_iter.cur_iter()) = Q.row(in_curve_iter.ijk_idx(in_curve_iter.cur_ijk()));
                else
                    R.row(in_curve_iter.cur_iter()) = Q1.row(in_curve_iter.ijk_idx(in_curve_iter.cur_ijk()));
                in_curve_iter.incr_iter();
            }

            // find matrix of free control point basis functions
            double t0 = MPI_Wtime();

#if defined(MFA_OVERLAYS) && defined(MFA_SEP_FREE_SUM)

            // see MFA_SEP_FREE_SUM in mfa.hpp
            // first dim: unknowns are E_i = sum over higher dims of free basis functions * control points (not normalized);
            // row normalization uses the full blending denominator sum_i N_i * S_i + sum Ncons, where S_i is the sum of the
            // free basis functions in the higher dims for column i
            // higher dims: unnormalized least squares fit of the free basis functions to E (no row normalization)
            VectorX<T> free_sums;
            FreeCtrlPtCurve(dim, t_idx, start_ijk, nin_pts(dim), Nfree, dim == 0 ? &free_sums : NULL);
            free_time   += (MPI_Wtime() - t0);
            t0          = MPI_Wtime();

            if (dim == 0)
            {
                for (auto i = 0; i < Nfree.rows(); i++)
                {
                    T sum = Nfree.row(i).dot(free_sums.transpose());
                    if (cons_type != ConsType::MFA_NO_CONSTRAINT && Ncons.rows() > i)
                        sum += Ncons.row(i).sum();
                    if (sum > 0.0)
                    {
                        Nfree.row(i) /= sum;
                        if (cons_type != ConsType::MFA_NO_CONSTRAINT && Ncons.rows() > i)
                            Ncons.row(i) /= sum;
                    }
                    else
                        fmt::print(stderr, "ComputeCtrlPtCurve(): row {} has 0.0 row sum for free and constraint basis functions in dim {} start_ijk [{}] nin_pts [{}]\n",
                                i, dim, start_ijk.transpose(), nin_pts.transpose());
                }
            }

#else

            FreeCtrlPtCurve(dim, t_idx, start_ijk, nin_pts(dim), Nfree);

            // timing
            free_time   += (MPI_Wtime() - t0);
            t0          = MPI_Wtime();

            // normalize Nfree and Ncons such that the row sum of Nfree + Ncons = 1.0

#ifdef MFA_TBB

            static affinity_partitioner ap;
            parallel_for (blocked_range<size_t>(0, Nfree.rows()), [&] (blocked_range<size_t>& r)
            {
                for (auto i = r.begin(); i < r.end(); i++)

#else

                for (auto i = 0; i < Nfree.rows(); i++)

#endif

                {
                    bool error = false;
                    T sum = Nfree.row(i).sum();

                    // debug
//                     if (cons_type != ConsType::MFA_NO_CONSTRAINT && Ncons.rows() == 0)
//                         fmt::print(stderr, "ComputeCtrlPtCurve(): did not find any constraints\n");

                    if (cons_type != ConsType::MFA_NO_CONSTRAINT && Ncons.rows() > i)
                        sum += Ncons.row(i).sum();
                    if (sum > 0.0)
                    {
                        Nfree.row(i) /= sum;
                        if (cons_type != ConsType::MFA_NO_CONSTRAINT && Ncons.rows() > i)
                            Ncons.row(i) /= sum;
                    }
                    else
//                         throw MFAError(fmt::format("ComputeCtrlPtCurve(): row {} has 0.0 row sum for free and constraint basis functions in dim {}",
//                                 i, dim));
                        fmt::print(stderr, "ComputeCtrlPtCurve(): row {} has 0.0 row sum for free and constraint basis functions in dim {} start_ijk [{}] nin_pts [{}]\n",
                                i, dim, start_ijk.transpose(), nin_pts.transpose());
                }

#ifdef MFA_TBB

            }, ap);

#endif

#endif      // MFA_SEP_FREE_SUM

            norm_time += (MPI_Wtime() - t0);                    // timing

            // R is the right hand side needed for solving N * P = R
            if (Pcons.rows())
                R -= Ncons * Pcons;

            // solve
            t0 = MPI_Wtime();
#if defined(MFA_OVERLAYS) && defined(MFA_CACHE_FREE)
            // reuse the factorization if Nfree is exactly the same as for the previous curve (see MFA_CACHE_FREE in mfa.hpp)
            if (cur_free_cache)
            {
                FreeCurveCache& fc = *cur_free_cache;
                if (!(fc.ldlt_valid && fc.N_last.rows() == Nfree.rows() && fc.N_last.cols() == Nfree.cols() && fc.N_last == Nfree))
                {
                    fc.ldlt.compute(Nfree.transpose() * Nfree);
                    fc.N_last       = Nfree;
                    fc.ldlt_valid   = true;
                }
                P = fc.ldlt.solve(Nfree.transpose() * R);
            }
            else
#endif
            P = (Nfree.transpose() * Nfree).ldlt().solve(Nfree.transpose() * R);
            solve_time += (MPI_Wtime() - t0);
        }

#if defined(MFA_OVERLAYS) && defined(MFA_SEP_FREE_SUM)

        // sum of the free basis functions of tensor t in the dims higher than the current dim, evaluated at param,
        // for the column of control points through the given anchor in the current dim
        // computed as the product over higher dims k of the 1-d sums over the control points of t in dim k
        // (exact when the local knot vectors in dim k do not depend on the anchor in the other dims)
        // helper function for FreeCtrlPtCurve
        T FreeSumHigherDims(
                int                     dim,                // current dimension
                const TensorProduct<T>& t,                  // tensor of free control points
                const vector<KnotIdx>&  anchor,             // anchor of the control point column (current dim set by caller)
                const VectorX<T>&       param)              // params of the curve in all dims (higher dims used)
        {
            T                   sum = 1.0;
            vector<KnotIdx>     a = anchor;
            vector<KnotIdx>     loc_knot_idxs;
            vector<T>           loc_knots;
            vector<T>           N;

            for (auto k = dim + 1; k < dom_dim; k++)
            {
#ifdef MFA_CACHE_FREE
                // memoized 1-d sum, key: anchor in the other dims (anchor[k] does not matter, set to 0), dim k appended,
                // param in dim k (see MFA_CACHE_FREE in mfa.hpp)
                std::pair<vector<KnotIdx>, T> key;
                if (cur_free_cache)
                {
                    key.first       = anchor;
                    key.first[k]    = 0;
                    key.first.push_back(k);
                    key.second      = param(k);
                    auto it = cur_free_cache->sum_memo.find(key);
                    if (it != cur_free_cache->sum_memo.end())
                    {
                        sum *= it->second;
                        continue;
                    }

#ifdef MFA_CACHE_FREE_KNOTS
                    // local knot vectors of all control points of t in dim k for this anchor key, computed once per key
                    // the sum below is the same computation as the uncached version, on the same knot values
                    // (see MFA_CACHE_FREE_KNOTS in mfa.hpp)
                    auto kit = cur_free_cache->knots_memo.find(key.first);
                    if (kit == cur_free_cache->knots_memo.end())
                    {
                        int pk      = mfa_data.p(k);
                        int nk      = pk + 2;
                        int nctrl   = t.nctrl_pts(k);
                        vector<T> all_loc_knots(nctrl * nk);
                        loc_knot_idxs.resize(nk);
                        for (auto j = 0; j < nctrl; j++)
                        {
                            a[k] = mfa_data.tmesh.ctrl_pt_anchor_dim(k, t, j);
                            mfa_data.tmesh.knot_intersections_dim(a, loc_knot_idxs, k);
                            for (auto n = 0; n < nk; n++)
                                all_loc_knots[j * nk + n] = mfa_data.tmesh.all_knots[k][loc_knot_idxs[n]];
                        }
                        a[k] = anchor[k];
                        kit = cur_free_cache->knots_memo.emplace(key.first, std::move(all_loc_knots)).first;
                    }
                    const vector<T>& all_loc_knots = kit->second;
                    int nk      = mfa_data.p(k) + 2;
                    int nctrl   = t.nctrl_pts(k);
                    N.resize(nk - 1);

                    // local knot vectors are nondecreasing in j: binary search for the first j whose support end >= param
                    int lo = 0, hi = nctrl;
                    while (lo < hi)
                    {
                        int mid = (lo + hi) / 2;
                        if (all_loc_knots[mid * nk + nk - 1] < param(k))
                            lo = mid + 1;
                        else
                            hi = mid;
                    }

                    T sum_k = 0.0;
                    for (auto j = lo; j < nctrl; j++)
                    {
                        const T* lk = &all_loc_knots[j * nk];
                        if (lk[0] > param(k))
                            break;
                        sum_k += mfa_data.OneBasisFun(k, param(k), lk, N.data());
                    }
                    cur_free_cache->sum_memo[key] = sum_k;
                    sum *= sum_k;
                    continue;
#endif
                }
#endif
                int pk = mfa_data.p(k);
                loc_knot_idxs.resize(pk + 2);
                loc_knots.resize(pk + 2);
                N.resize(pk + 1);
                // local knot vector of control point j in dim k
                auto local_knots_k = [&](int j)
                {
                    a[k] = mfa_data.tmesh.ctrl_pt_anchor_dim(k, t, j);
                    mfa_data.tmesh.knot_intersections_dim(a, loc_knot_idxs, k);
                    for (auto n = 0; n < loc_knot_idxs.size(); n++)
                        loc_knots[n] = mfa_data.tmesh.all_knots[k][loc_knot_idxs[n]];
                };

                // local knot vectors are nondecreasing in j: binary search for the first j whose support end >= param
                int lo = 0, hi = t.nctrl_pts(k);
                while (lo < hi)
                {
                    int mid = (lo + hi) / 2;
                    local_knots_k(mid);
                    if (loc_knots.back() < param(k))
                        lo = mid + 1;
                    else
                        hi = mid;
                }

                T sum_k = 0.0;
                for (auto j = lo; j < t.nctrl_pts(k); j++)
                {
                    local_knots_k(j);
                    if (loc_knots.front() > param(k))
                        break;
                    sum_k += mfa_data.OneBasisFun(k, param(k), loc_knots.data(), N.data());
                }
                a[k] = anchor[k];
#ifdef MFA_CACHE_FREE
                if (cur_free_cache)
                    cur_free_cache->sum_memo[key] = sum_k;
#endif
                sum *= sum_k;
            }
            return sum;
        }

#endif

        // computes curve of free control points basis functions in one dimension
        // matrix Nfree of basis functions is m rows x n columns, where
        //  m is number of input points covered by constraints and free control points
        //  n is number of free control points
        // the curve of input points may not be in the tensor of control points, but can be in a neighbor if the
        //  curve is in the constraint region in a dim. orthogonal to the current dim.
        // helper function for ComputeCtrlPtCurve
        void FreeCtrlPtCurve(
                int                 dim,                // current dimension
                TensorIdx           t_idx,              // index of tensor of control points
                const VectorXi&     start_ijk,          // multidim index of first input point for the curve, including constraints
                size_t              npts,               // number of input points in current dim, including constraints
                MatrixX<T>&         Nfree,              // (output) matrix of free control points basis functions
                VectorX<T>*         free_sums = NULL)   // (optional output) sum of free basis functions in higher dims per column
        {
            auto&               t = mfa_data.tmesh.tensor_prods[t_idx];
            vector<KnotIdx>     anchor(dom_dim);                                       // control point anchor
            Nfree = MatrixX<T>::Zero(npts, t.nctrl_pts(dim));

            // local knot vector
            vector<KnotIdx> local_knot_idxs(mfa_data.p(dim) + 2);                               // local knot indices for current dim
            vector<T> local_knots(mfa_data.p(dim) + 2);                                         // local knot vector for current dim

#if 0

            // TODO: decide whether there is enough parallelism, if so, update TBB for serial version below
            // TODO: if this is used, needs to be carefully reviewed and updated, not current

// #ifdef MFA_TBB  // TBB

            VolIterator dom_iter(ndom_pts, dom_starts, input.ndom_pts()); // iterator over input points
            VolIterator free_iter(t.nctrl_pts);                         // iterator over free control points

            enumerable_thread_specific<vector<KnotIdx>>         thread_local_knot_idxs(mfa_data.p(dim) + 2);// local knot idices
            enumerable_thread_specific<vector<T>>               thread_local_knots(mfa_data.p(dim) + 2);    // local knot values
            enumerable_thread_specific<VectorXi>                thread_dom_ijk(mfa_data.dom_dim);           // multidim index of domain point
            enumerable_thread_specific<VectorXi>                thread_free_ijk(mfa_data.dom_dim);          // multidim index of control point
            enumerable_thread_specific<vector<KnotIdx>>         thread_anchor(mfa_data.dom_dim);            // anchor of control point
            static affinity_partitioner                         ap;
            parallel_for (blocked_range2d<size_t>(0, dom_iter.tot_iters(), 0, free_iter.tot_iters()), [&] (blocked_range2d<size_t>& r)
            {
                for (auto i = r.cols().begin(); i < r.cols().end(); i++)                                // for control points
                {
                    free_iter.idx_ijk(i, thread_free_ijk.local());                                      // ijk of domain point
                    mfa_data.tmesh.ctrl_pt_anchor(t, thread_free_ijk.local(), thread_anchor.local());   // anchor of control point

                    // local knot vector
                    mfa_data.tmesh.knot_intersections_dim(thread_anchor.local(), t_idx, true, thread_local_knot_idxs.local(), dim);
                    for (auto n = 0; n < thread_local_knot_idxs.local().size(); n++)
                        thread_local_knots.local()[n] = mfa_data.tmesh.all_knots[dim][thread_local_knot_idxs.local()[n]];

                    for (auto j = r.rows().begin(); j < r.rows().end(); j++)                            // for input domain points
                    {
                        dom_iter.idx_ijk(j, thread_dom_ijk.local());                                    // ijk of domain point
                        T u = input.params->param_grid[dim][thread_dom_ijk.local()(dim)];               // parameter of current input point
                        Nfree(j, i) = mfa_data.OneBasisFun(dim, u, thread_local_knots.local());         // basis function
                    }       // for blocked range rows, ie, input domain points
                }       // for blocked range cols, ie, control points
            }, ap); // parallel for

#else           // serial

            VectorX<T> param(dom_dim);

            // for start of the curve, for dims prior to current dim, find anchor and param
            // those dims are in control point index space for the current tensor
            for (auto i = 0; i < dim; i++)
            {
                mfa_data.tmesh.knot_idx_ofst(t, t.knot_mins[i], start_ijk(i), i, true, anchor[i]);                     // computes anchor as offset from start of tensor
                param(i)    = mfa_data.tmesh.all_knots[i][anchor[i]];
            }

            // for the start of the curve, for current dim. and higher, find param
            // these dims are in the input point index space
            for (auto i = dim; i < dom_dim; i++)
                param(i) = input.params->param_grid[i][start_ijk(i)];

#if defined(MFA_OVERLAYS) && defined(MFA_SEP_FREE_SUM)
            VectorX<T> curve_param = param;                                         // actual params of the curve, before clamping below
#endif

            // for the start of the curve, for higher than the current dim, find anchor
            // these dims are in the input point space
            // in the current dim, the anchor coordinate will be replaced below by the control point anchor
            for (auto i = dim + 1; i < dom_dim; i++)
            {
                // the curve may lie in the margin of input points outside the tensor in a higher dim
                // the anchor must be inside the tensor, so for a margin curve use the param of the nearest input point inside the tensor
                // this gives the same local knot vector in the current dim as the curve at the edge of the tensor
                T min_param = mfa_data.tmesh.all_knots[i][t.knot_mins[i]];
                T max_param = mfa_data.tmesh.all_knots[i][t.knot_maxs[i]];
                if (param(i) < min_param)
                {
                    // first input point with param >= min_param
                    param(i) = input.params->param_grid[i][mfa_data.tmesh.all_knot_param_idxs[i][t.knot_mins[i]]];
                }
                else if (param(i) > max_param)
                {
                    // last input point with param <= max_param
                    size_t idx = mfa_data.tmesh.all_knot_param_idxs[i][t.knot_maxs[i]];
                    if (input.params->param_grid[i][idx] > max_param)
                        idx--;
                    param(i) = input.params->param_grid[i][idx];
                }

                // if param == 0, FindSpan finds the last 0-value knot span, but we want the first control point anchor, which is an earlier span
                if (param(i) == 0.0)
                    anchor[i] = (mfa_data.p(i) + 1) / 2;
                else if (param(i) == 1.0)
                    anchor[i] = mfa_data.tmesh.all_knots[i].size() - 2 - (mfa_data.p(i) + 1) / 2;
                else
                    anchor[i] = mfa_data.tmesh.FindSpan(i, param(i), t);
            }

#if defined(MFA_OVERLAYS) && defined(MFA_SEP_FREE_SUM)
            if (free_sums)
                free_sums->resize(t.nctrl_pts(dim));
#endif

#if defined(MFA_OVERLAYS) && defined(MFA_CACHE_FREE)
            // column cache is valid only for the same input point range in the current dim
            FreeCurveCache* fc = cur_free_cache;
            if (fc && (fc->start != start_ijk(dim) || fc->Ncols.rows() != npts || fc->Ncols.cols() != t.nctrl_pts(dim)))
            {
                fc->start = start_ijk(dim);
                fc->Ncols.resize(npts, t.nctrl_pts(dim));
                fc->col_knot_idxs.assign(t.nctrl_pts(dim), vector<KnotIdx>());
                fc->col_valid.assign(t.nctrl_pts(dim), false);
            }

#ifdef MFA_CACHE_FREE_CURVE
            // per-curve version of the loop below, same values and arithmetic order (see MFA_CACHE_FREE_CURVE in mfa.hpp)
            if (fc)
            {
                int nctrl   = t.nctrl_pts(dim);
                int nkd     = mfa_data.p(dim) + 2;

                // anchors of the control points in the current dim
                if (fc->col_anchors.size() != nctrl)
                {
                    fc->col_anchors.resize(nctrl);
                    for (auto i = 0; i < nctrl; i++)
                        fc->col_anchors[i] = mfa_data.tmesh.ctrl_pt_anchor_dim(dim, t, i);
                }

                // local knot vectors of all columns, for the curve's anchors in the other dims
                vector<KnotIdx> ckey = anchor;
                ckey[dim] = 0;
                auto cit = fc->col_knots_memo.find(ckey);
                if (cit == fc->col_knots_memo.end())
                {
                    std::pair<vector<KnotIdx>, vector<T>> v;
                    v.first.resize(nctrl * nkd);
                    v.second.resize(nctrl * nkd);
                    for (auto i = 0; i < nctrl; i++)
                    {
                        anchor[dim] = fc->col_anchors[i];
                        mfa_data.tmesh.knot_intersections_dim(anchor, local_knot_idxs, dim);
                        for (auto n = 0; n < nkd; n++)
                        {
                            v.first[i * nkd + n]    = local_knot_idxs[n];
                            v.second[i * nkd + n]   = mfa_data.tmesh.all_knots[dim][local_knot_idxs[n]];
                        }
                    }
                    cit = fc->col_knots_memo.emplace(ckey, std::move(v)).first;
                }
                const vector<KnotIdx>&  col_idxs    = cit->second.first;
                const vector<T>&        col_knots   = cit->second.second;

                // columns of Nfree, reused if the local knot vector and input points are the same as cached
                vector<T> Nscratch(nkd - 1);
                for (auto i = 0; i < nctrl; i++)
                {
                    const KnotIdx* idxs = &col_idxs[i * nkd];
                    if (fc->col_valid[i] && std::equal(idxs, idxs + nkd, fc->col_knot_idxs[i].begin()))
                        Nfree.col(i) = fc->Ncols.col(i);
                    else
                    {
                        for (auto j = 0; j < npts; j++)
                        {
                            T u = input.params->param_grid[dim][start_ijk(dim) + j];
                            Nfree(j, i) = mfa_data.OneBasisFun(dim, u, &col_knots[i * nkd], Nscratch.data());
                        }
                        fc->Ncols.col(i) = Nfree.col(i);
                        fc->col_knot_idxs[i].assign(idxs, idxs + nkd);
                        fc->col_valid[i] = true;
                    }
                }

#ifdef MFA_SEP_FREE_SUM
                // sums of the free basis functions in the higher dims, product over higher dims k of the 1-d sums
                // in dim k, for all columns at once (same as FreeSumHigherDims for each column)
                if (free_sums)
                {
                    free_sums->setOnes();
                    for (auto k = dim + 1; k < dom_dim; k++)
                    {
                        std::pair<vector<KnotIdx>, T> skey;
                        skey.first      = anchor;
                        skey.first[dim] = 0;
                        skey.first[k]   = 0;
                        skey.first.push_back(k);
                        skey.second     = curve_param(k);

                        auto sit = fc->curve_sum_memo.find(skey);
                        if (sit == fc->curve_sum_memo.end())
                        {
                            int nk      = mfa_data.p(k) + 2;
                            int nctrl_k = t.nctrl_pts(k);

                            // local knot vectors in dim k of all control points in dim k, for every column
                            auto xit = fc->cross_knots_memo.find(skey.first);
                            if (xit == fc->cross_knots_memo.end())
                            {
                                vector<T>       xk(nctrl * nctrl_k * nk);
                                vector<KnotIdx> a = anchor;
                                vector<KnotIdx> idxs(nk);
                                for (auto i = 0; i < nctrl; i++)
                                {
                                    a[dim] = fc->col_anchors[i];
                                    for (auto j = 0; j < nctrl_k; j++)
                                    {
                                        a[k] = mfa_data.tmesh.ctrl_pt_anchor_dim(k, t, j);
                                        mfa_data.tmesh.knot_intersections_dim(a, idxs, k);
                                        for (auto n = 0; n < nk; n++)
                                            xk[(i * nctrl_k + j) * nk + n] = mfa_data.tmesh.all_knots[k][idxs[n]];
                                    }
                                }
                                xit = fc->cross_knots_memo.emplace(skey.first, std::move(xk)).first;
                            }
                            const vector<T>& xk = xit->second;

                            T           u = curve_param(k);
                            vector<T>   sums(nctrl);
                            vector<T>   N(nk - 1);
                            for (auto i = 0; i < nctrl; i++)
                            {
                                const T* ki = &xk[i * nctrl_k * nk];

                                // local knot vectors are nondecreasing in j: binary search for the first j whose support end >= u
                                int lo = 0, hi = nctrl_k;
                                while (lo < hi)
                                {
                                    int mid = (lo + hi) / 2;
                                    if (ki[mid * nk + nk - 1] < u)
                                        lo = mid + 1;
                                    else
                                        hi = mid;
                                }

                                T sum_k = 0.0;
                                for (auto j = lo; j < nctrl_k; j++)
                                {
                                    const T* lk = &ki[j * nk];
                                    if (lk[0] > u)
                                        break;
                                    sum_k += mfa_data.OneBasisFun(k, u, lk, N.data());
                                }
                                sums[i] = sum_k;
                            }
                            sit = fc->curve_sum_memo.emplace(skey, std::move(sums)).first;
                        }

                        const vector<T>& sums = sit->second;
                        for (auto i = 0; i < nctrl; i++)
                            (*free_sums)(i) *= sums[i];
                    }
                }
#endif

                return;
            }
#endif  // MFA_CACHE_FREE_CURVE

#endif

            for (auto i = 0; i < t.nctrl_pts(dim); i++)                                                 // for all control points in current dim
            {
                // anchor of control point in current dim
                anchor[dim] = mfa_data.tmesh.ctrl_pt_anchor_dim(dim, t, i);

                // local knot vector in currrent dimension
#if defined(MFA_TMESH)
                mfa_data.tmesh.knot_intersections_dim(anchor, t_idx, local_knot_idxs, dim);             // local knot indices in current dim
#elif defined(MFA_OVERLAYS)
                mfa_data.tmesh.knot_intersections_dim(anchor, local_knot_idxs, dim);                    // local knot indices in current dim
#endif
                for (auto n = 0; n < local_knot_idxs.size(); n++)                                       // local knots in only current dim
                    local_knots[n] = mfa_data.tmesh.all_knots[dim][local_knot_idxs[n]];

#if defined(MFA_OVERLAYS) && defined(MFA_CACHE_FREE)
                // reuse the column if the local knot vector and input points are the same as cached
                // (see MFA_CACHE_FREE in mfa.hpp)
                if (fc)
                {
                    if (fc->col_valid[i] && fc->col_knot_idxs[i] == local_knot_idxs)
                        Nfree.col(i) = fc->Ncols.col(i);
                    else
                    {
                        for (auto j = 0; j < npts; j++)
                        {
                            T u = input.params->param_grid[dim][start_ijk(dim) + j];
                            Nfree(j, i) = mfa_data.OneBasisFun(dim, u, local_knots);
                        }
                        fc->Ncols.col(i)        = Nfree.col(i);
                        fc->col_knot_idxs[i]    = local_knot_idxs;
                        fc->col_valid[i]        = true;
                    }
                }
                else
#endif
                for (auto j = 0; j < npts; j++)                                                         // for all input points (for this tensor) in current dim
                {
                    T u = input.params->param_grid[dim][start_ijk(dim) + j];                            // parameter of current input point
                    Nfree(j, i) = mfa_data.OneBasisFun(dim, u, local_knots);                            // basis function

                    // debug
//                     if (t_idx == 3 && dim == 1 && start_ijk(0) == 0 && start_ijk(1) == 15 && j >= 40 && j <= 44)
//                     if (t_idx == 3 && dim == 1 && start_ijk(0) == 0 && j >= 0 && j <= 5)
//                         fmt::print(stderr, "FreeCtrlPtCurve: Nfree({}, {}) = {} u {} start_ijk {} npts {} anchor [{}] local_knot_idxs [{}]\n",
//                                 j, i, Nfree(j, i), u, start_ijk(dim), npts, fmt::join(anchor, ","), fmt::join(local_knot_idxs, ","));
                }

#if defined(MFA_OVERLAYS) && defined(MFA_SEP_FREE_SUM)
                // sum of the free basis functions of this tensor in the higher dims at the curve's params, for column i
                // (see MFA_SEP_FREE_SUM in mfa.hpp)
                if (free_sums)
                    (*free_sums)(i) = FreeSumHigherDims(dim, t, anchor, curve_param);
#endif

            }       // control points

#endif          // TBB or serial

        }

        // free control points matrix of basis functions
        // matrix Nfree of basis functions is m rows x n columns, where
        // m is number of input points covered by constraints and free control points
        // n is number of free control points
        // helper function for EncodeTensorLocalUnified
        // returns max number of nonzeros in any column
        int  FreeCtrlPtMat(TensorIdx            t_idx,              // index of tensor of control points
                           VectorXi&            ndom_pts,           // number of relevant input points in each dim, covering constraints
                           VectorXi&            dom_starts,         // starting offsets of relevant input points in each dim, covering constraints
                           MatrixX<T>&          Nfree)              // (output) matrix of free control points basis functions
        {
            TensorProduct<T>&   t = mfa_data.tmesh.tensor_prods[t_idx];
            vector<KnotIdx>     anchor(dom_dim);                                       // control point anchor
            Nfree = MatrixX<T>::Zero(ndom_pts.prod(), t.ctrl_pts.rows());
            int max_nnz_col = 0;                                                                // max num nonzeros in any column

            // debug
            fmt::print(stderr, "Nfree has {} rows and {} columns\n", Nfree.rows(), Nfree.cols());

            // local knot vector
            vector<vector<KnotIdx>> local_knot_idxs(dom_dim);                          // local knot indices
            vector<vector<T>> local_knots(dom_dim);                                    // local knot vector for current dim in parameter space
            for (auto k = 0; k < dom_dim; k++)
            {
                local_knot_idxs[k].resize(mfa_data.p(k) + 2);
                local_knots[k].resize(mfa_data.p(k) + 2);
            }

#ifdef MFA_TBB  // TBB

            VolIterator dom_iter(ndom_pts, dom_starts, input.ndom_pts()); // iterator over input points
            VolIterator free_iter(t.nctrl_pts);                         // iterator over free control points

            enumerable_thread_specific<vector<vector<KnotIdx>>> thread_local_knot_idxs(dom_dim);   // local knot idices
            enumerable_thread_specific<vector<vector<T>>>       thread_local_knots(dom_dim);       // local knot idices
            enumerable_thread_specific<VectorXi>                thread_dom_ijk(dom_dim);           // multidim index of domain point
            enumerable_thread_specific<VectorXi>                thread_free_ijk(dom_dim);          // multidim index of control point
            enumerable_thread_specific<vector<KnotIdx>>         thread_anchor(dom_dim);            // anchor of control point
            enumerable_thread_specific<vector<int>>             thread_nnz_col(Nfree.cols(), 0);            // number of nonzeros in each column
            static affinity_partitioner                         ap;
            parallel_for (blocked_range2d<size_t>(0, dom_iter.tot_iters(), 0, free_iter.tot_iters()), [&] (blocked_range2d<size_t>& r)
            {
                for (auto i = r.cols().begin(); i < r.cols().end(); i++)                                // for control points
                {
                    if (i == r.cols().begin())
                    {
                        for (auto k = 0; k < dom_dim; k++)
                        {
                            thread_local_knot_idxs.local()[k].resize(mfa_data.p(k) + 2);
                            thread_local_knots.local()[k].resize(mfa_data.p(k) + 2);
                        }
                    }

                    free_iter.idx_ijk(i, thread_free_ijk.local());                                      // ijk of domain point
                    mfa_data.tmesh.ctrl_pt_anchor(t, thread_free_ijk.local(), thread_anchor.local());   // anchor of control point

                    // local knot vector
#if defined(MFA_TMESH)
                    mfa_data.tmesh.knot_intersections(thread_anchor.local(), t_idx, thread_local_knot_idxs.local());
#elif defined(MFA_OVERLAYS)
                    mfa_data.tmesh.knot_intersections(thread_anchor.local(), thread_local_knot_idxs.local());
#endif
                    for (auto k = 0; k < dom_dim; k++)
                    {
                        for (auto n = 0; n < thread_local_knot_idxs.local()[k].size(); n++)
                            thread_local_knots.local()[k][n] = mfa_data.tmesh.all_knots[k][thread_local_knot_idxs.local()[k][n]];
                    }

                    for (auto j = r.rows().begin(); j < r.rows().end(); j++)                            // for input domain points
                    {
                        dom_iter.idx_ijk(j, thread_dom_ijk.local());                                    // ijk of domain point
                        for (auto k = 0; k < dom_dim; k++)
                        {
                            T u = input.params->param_grid[k][thread_dom_ijk.local()(k)];               // parameter of current input point
                            T B = mfa_data.OneBasisFun(k, u, thread_local_knots.local()[k]);                           // basis function
                            Nfree(j, i) = (k == 0 ? B : Nfree(j, i) * B);
                        }
                        if (Nfree(j, i) != 0.0)
                            thread_nnz_col.local()[i]++;
                    }       // for blocked range rows, ie, input domain points
                }       // for blocked range cols, ie, control points
            }, ap); // parallel for

            // combine thread-safe nnz_col
            vector<int> nnz_col(Nfree.cols(), 0);       // nonzeros in each column of Nfree, summed from threads
            thread_nnz_col.combine_each([&](const vector<int>& nnzs)
            {
                for (auto i = 0; i < Nfree.cols(); i++)
                {
                    nnz_col[i]  += nnzs[i];
                    if (nnz_col[i] > max_nnz_col)
                        max_nnz_col = nnz_col[i];
                }
            });

#else           // serial

            VolIterator free_iter(t.nctrl_pts);                         // iterator over free control points
            while (!free_iter.done())
            {
                VectorXi ijk(dom_dim);                                                 // ijk of current control point
                free_iter.idx_ijk(free_iter.cur_iter(), ijk);

                // anchor of control point
                mfa_data.tmesh.ctrl_pt_anchor(t, ijk, anchor);

                // local knot vector
#if defined(MFA_TMESH)
                mfa_data.tmesh.knot_intersections(anchor, t_idx, local_knot_idxs);
#elif defined(MFA_OVERLAYS)
                mfa_data.tmesh.knot_intersections(anchor, local_knot_idxs);
#endif
                for (auto k = 0; k < dom_dim; k++)
                    for (auto n = 0; n < local_knot_idxs[k].size(); n++)
                        local_knots[k][n] = mfa_data.tmesh.all_knots[k][local_knot_idxs[k][n]];

                int nnz_col = 0;                                                                // num nonzeros in current column

                VolIterator dom_iter(ndom_pts, dom_starts, input.ndom_pts());                     // iterator over input points
                while (!dom_iter.done())
                {
                    for (auto k = 0; k < dom_dim; k++)                                 // for all dims
                    {
                        T u = input.params->param_grid[k][dom_iter.idx_dim(k)];                 // parameter of current input point
                        T B = mfa_data.OneBasisFun(k, u, local_knots[k]);                       // basis function
                        Nfree(dom_iter.cur_iter(), free_iter.cur_iter()) =
                            (k == 0 ? B : Nfree(dom_iter.cur_iter(), free_iter.cur_iter()) * B);
                    }       // for all dims
                    if (Nfree(dom_iter.cur_iter(), free_iter.cur_iter()) != 0.0)
                        nnz_col++;
                    dom_iter.incr_iter();
                }       // domain point iterator

                if (nnz_col > max_nnz_col)
                    max_nnz_col = nnz_col;
                free_iter.incr_iter();
            }       // free control point iterator

#endif          // TBB or serial

            return max_nnz_col;
        }

        // free control points matrix of basis functions
        // helper function for EncodeTensorLocalUnified
        // sparse matrix version; not used for now, but might be in the future
        void FreeCtrlPtMatSparse(TensorIdx          t_idx,              // index of tensor of control points
                                 VectorXi&          ndom_pts,           // number of relevant input points in each dim
                                 VectorXi&          dom_starts,         // starting offsets of relevant input points in each dim
                                 SparseMatrixX<T>&  Nfree_sparse)       // (output) matrix of free control points basis functions
        {
            typedef Eigen::Triplet<T> Triplet;                                                  // (row, column, value)
            vector<Triplet> coeffs;                                                             // nonzero coefficients

            TensorProduct<T>&   t = mfa_data.tmesh.tensor_prods[t_idx];
            vector<KnotIdx>     anchor(dom_dim);                                       // control point anchor

            // local knot vector
            vector<vector<KnotIdx>> local_knot_idxs(dom_dim);                          // local knot indices
            vector<vector<T>> local_knots(dom_dim);                                    // local knot vector for current dim in parameter space
            for (auto k = 0; k < dom_dim; k++)
            {
                local_knot_idxs[k].resize(mfa_data.p(k) + 2);
                local_knots[k].resize(mfa_data.p(k) + 2);
            }

            // iterator over free control points
            VolIterator free_iter(t.nctrl_pts);
            while (!free_iter.done())
            {
                VectorXi ijk(dom_dim);                                                 // ijk of current control point
                free_iter.idx_ijk(free_iter.cur_iter(), ijk);

                // anchor of control point
                mfa_data.tmesh.ctrl_pt_anchor(t, ijk, anchor);

                // local knot vector
#if defined(MFA_TMESH)
                mfa_data.tmesh.knot_intersections(anchor, t_idx, local_knot_idxs);
#elif defined(MFA_OVERLAYS)
                mfa_data.tmesh.knot_intersections(anchor, local_knot_idxs);
#endif
                for (auto k = 0; k < dom_dim; k++)
                    for (auto n = 0; n < local_knot_idxs[k].size(); n++)
                        local_knots[k][n] = mfa_data.tmesh.all_knots[k][local_knot_idxs[k][n]];

                // iterator over input points
                VolIterator dom_iter(ndom_pts, dom_starts, input.ndom_pts());
                while (!dom_iter.done())
                {
                    T v;                                                                        // basis function value
                    for (auto k = 0; k < dom_dim; k++)                                 // for all dims
                    {
                        int p = mfa_data.p(k);                                                  // degree of current dim.
                        T u = input.params->param_grid[k][dom_iter.idx_dim(k)];                             // parameter of current input point
                        T B = mfa_data.OneBasisFun(k, u, local_knots[k]);                       // basis function
                        v = (k == 0 ? B : v * B);
                    }       // for all dims

                    coeffs.push_back(Triplet(dom_iter.cur_iter(), free_iter.cur_iter(), v));
                    dom_iter.incr_iter();
                }       // domain point iterator

                free_iter.incr_iter();
            }       // free control point iterator

            Nfree_sparse.setFromTriplets(coeffs.begin(), coeffs.end());
        }

#if defined MFA_TMESH

        // constraint control points matrix of basis functions
        // Ncons needs to be sized correctly by caller
        // helper function for EncodeTensorLocalUnified and EncodeTensorLocalSeparable
        void ConsCtrlPtMat(TensorIdx                t_idx,              // tensor being decoded
                           VectorXi&                ndom_pts,           // number of relevant input points in each dim
                           VectorXi&                dom_starts,         // starting offsets of relevant input points in each dim
                           vector<vector<KnotIdx>>& anchors,            // anchors of constraint control points
                           vector<TensorIdx>&       t_idx_anchors,      // tensors containing corresponding anchors
                           MatrixX<T>&              Ncons,              // (output) matrix of constraint control points basis functions, allocated by caller
                           std::vector<double>&     times)              // timing (for debugging) allocated and initialized by caller
        {
            // typing shortcuts
            auto& tmesh     = mfa_data.tmesh;
            auto& all_knots = tmesh.all_knots;
            auto& p         = mfa_data.p;
            auto& t         = tmesh.tensor_prods[t_idx];                                    // current tensor product

            Ncons = MatrixX<T>::Constant(Ncons.rows(), Ncons.cols(), -1);                   // basis functions, -1 means unassigned so far

            // local knot vector
            vector<vector<KnotIdx>> local_knot_idxs(dom_dim);                               // local knot indices
            vector<vector<T>> local_knots(dom_dim);                                         // local knot vector for current dim in parameter space
            for (auto k = 0; k < dom_dim; k++)
            {
                local_knot_idxs[k].resize(mfa_data.p(k) + 2);
                local_knots[k].resize(mfa_data.p(k) + 2);
            }

            // iterator over input points
            VolIterator dom_iter(ndom_pts, dom_starts, input.ndom_pts());

            // params of starting and ending input points
            VectorXi start_ijk(dom_dim), end_ijk(dom_dim);                                  // ijk of start and end input points of curve
            dom_iter.idx_ijk(0, start_ijk);
            dom_iter.idx_ijk(dom_iter.tot_iters() - 1, end_ijk);
            VectorX<T> start_params(dom_dim), end_params(dom_dim);                          // params of start and end input points of curve
            for (auto i = 0 ; i < dom_dim; i++)
            {
                start_params[i] = input.params->param_grid[i][start_ijk(i)];
                end_params[i]   = input.params->param_grid[i][end_ijk(i)];
            }

            // range of anchors covering starting and ending input points
            vector<vector<KnotIdx>> start_anchors, end_anchors;                             // anchors for starting input point and ending input point
            TensorIdx start_found_idx   = tmesh.anchors(start_params, 0, start_anchors);    // 0 is the seed for searching for the correct tensor TODO
            TensorIdx end_found_idx     = tmesh.anchors(end_params, 0, end_anchors);        // 0 is the seed for searching for the correct tensor TODO

            // (global) extents of original anchors expanded for adjacent tensors
            vector<vector<KnotIdx>> start_anchor_extents(dom_dim), end_anchor_extents(dom_dim);
            tmesh.expand_anchors(start_anchors, start_found_idx, start_anchor_extents);
            tmesh.expand_anchors(end_anchors, end_found_idx, end_anchor_extents);

            // check anchor extents for global edges
            for (auto i = 0; i < dom_dim; i++)
            {
                if (start_anchor_extents[i][0] < (p(i) + 1) / 2)
                    start_anchor_extents[i][0] = (p(i) + 1) / 2;
                if (end_anchor_extents[i][0] < (p(i) + 1) / 2)
                    end_anchor_extents[i][0] = (p(i) + 1) / 2;

                if (start_anchor_extents[i][1] >= all_knots[i].size() - (p(i) + 1) / 2)
                    start_anchor_extents[i][1] = all_knots[i].size() - (p(i) + 1) / 2 - 1;
                if (end_anchor_extents[i][1] >= all_knots[i].size() - (p(i) + 1) / 2)
                    end_anchor_extents[i][1] = all_knots[i].size() - (p(i) + 1) / 2 - 1;
            }

            // debug
//             fmt::print(stderr, "ConsCtrlPtMat(): start_found_idx {} end_found_idx {} start_params [{}] end_params [{}] start_anchors[0] [{}] end_anchors[0] [{}] start_anchor_extents[0] [{}] end_anchor_extents[0] [{}]\n",
//                     start_found_idx, end_found_idx, start_params.transpose(), end_params.transpose(), fmt::join(start_anchors[0], ",") ,fmt::join(end_anchors[0], ","), fmt::join(start_anchor_extents[0], ","), fmt::join(end_anchor_extents[0], ","));

// #if 0   // debug: disable TBB to investigate timing in serial, re-enable TBB when done

#ifdef MFA_TBB  // TBB

            enumerable_thread_specific<vector<vector<KnotIdx>>> thread_local_knot_idxs(dom_dim);    // local knot idices
            enumerable_thread_specific<vector<vector<T>>>       thread_local_knots(dom_dim);        // local knot idices
            enumerable_thread_specific<VectorXi>                thread_dom_ijk(dom_dim);            // multidim index of domain point
            static affinity_partitioner                         ap;
            parallel_for (blocked_range2d<size_t>(0, Ncons.rows(), 0, Ncons.cols()), [&] (blocked_range2d<size_t>& r)
            {
                for (auto i = r.cols().begin(); i < r.cols().end(); i++)
                {
                    if (i == r.cols().begin())
                    {
                        for (auto k = 0; k < dom_dim; k++)
                        {
                            thread_local_knot_idxs.local()[k].resize(mfa_data.p(k) + 2);
                            thread_local_knots.local()[k].resize(mfa_data.p(k) + 2);
                        }
                    }

                    // skip control point if its anchor is too far away from any input points
                    bool skip = false;
                    for (auto j = 0; j < dom_dim; j++)
                    {
                        if (anchors[i][j]  < start_anchor_extents[j].front()  ||
                            anchors[i][j]  > end_anchor_extents[j].back())
                        {
                            skip = true;
                            break;
                        }
                    }
                    if (skip)
                        continue;

                    // local knot vector
                    mfa_data.tmesh.knot_intersections(anchors[i], t_idx_anchors[i], thread_local_knot_idxs.local());

                    for (auto k = 0; k < dom_dim; k++)
                    {
                        for (auto n = 0; n < thread_local_knot_idxs.local()[k].size(); n++)
                            thread_local_knots.local()[k][n] = mfa_data.tmesh.all_knots[k][thread_local_knot_idxs.local()[k][n]];
                    }

                    for (auto j = r.rows().begin(); j < r.rows().end(); j++)
                    {
                        dom_iter.idx_ijk(j, thread_dom_ijk.local());                        // ijk of domain point

                        // only compute rows (input points) within (p + 2) / 2 of tensor edge
                        bool keep = false;
                        for (auto k = 0; k < dom_dim; k++)                                  // for all dims
                        {
                            // min edge
                            if (thread_dom_ijk.local()(k) <= mfa_data.tmesh.all_knot_param_idxs[k][t.knot_mins[k] + (mfa_data.p(k) + 2) / 2])
                                keep = true;
                            // max edge
                            else if (thread_dom_ijk.local()(k) >= mfa_data.tmesh.all_knot_param_idxs[k][t.knot_maxs[k] - (mfa_data.p(k) + 2) / 2])
                                keep = true;
                        }
                        if (!keep)
                            continue;

                        // compute basis function
                        for (auto k = 0; k < dom_dim; k++)
                        {
                            T u = input.params->param_grid[k][thread_dom_ijk.local()(k)];       // parameter of current input point
                            T B = mfa_data.OneBasisFun(k, u, thread_local_knots.local()[k]);    // basis function
                            if (Ncons(j, i) == -1.0)                                            // unassigned so far
                                Ncons(j, i) = B;
                            else
                                Ncons(j, i) *= B;
                        }
                    }       // for blocked range rows
                }       // for blocked range cols
            }, ap); // parallel for

#else       // serial

            for (auto i = 0; i < Ncons.cols(); i++)                                             // for all constraint control points
            {
                // skip control point if its anchor is too far away from any input points
                bool skip = false;
                for (auto j = 0; j < dom_dim; j++)
                {
                    if (anchors[i][j]  < start_anchor_extents[j].front()  ||
                        anchors[i][j]  > end_anchor_extents[j].back())
                    {
                        skip = true;
                        break;
                    }
                }
                if (skip)
                    continue;

                // local knot vector
                double t0 = MPI_Wtime();                    // debug
                mfa_data.tmesh.knot_intersections(anchors[i], t_idx_anchors[i], local_knot_idxs);

                for (auto k = 0; k < dom_dim; k++)
                    for (auto n = 0; n < local_knot_idxs[k].size(); n++)
                        local_knots[k][n] = mfa_data.tmesh.all_knots[k][local_knot_idxs[k][n]];
                times[0] += (MPI_Wtime() - t0);             // debug

                // iterator over input points
                double t1 = MPI_Wtime();                    // debug
                dom_iter.reset();

                while (!dom_iter.done())
                {
                    // check if input point is within (p + 2) / 2 of tensor edge
                    bool keep = false;
                    for (auto k = 0; k < dom_dim; k++)                                          // for all dims
                    {
                        // min edge
                        if (dom_iter.idx_dim(k) <= mfa_data.tmesh.all_knot_param_idxs[k][t.knot_mins[k] + (mfa_data.p(k) + 2) / 2])
                            keep = true;
                        // max edge
                        else if (dom_iter.idx_dim(k) >= mfa_data.tmesh.all_knot_param_idxs[k][t.knot_maxs[k] - (mfa_data.p(k) + 2) / 2])
                            keep = true;
                    }
                    if (!keep)
                    {
                        dom_iter.incr_iter();
                        continue;
                    }

                    // debug
//                     fmt::print(stderr, "ConsCtrlPtMat: dom_starts [{}] anchors[{}] [{}] local_knot_idxs[0] [{}] local_knot_idxs[1] [{}]\n",
//                             dom_starts.transpose(), i, fmt::join(anchors[i], ","), fmt::join(local_knot_idxs[0], ","), fmt::join(local_knot_idxs[1], ","));

                    // compute basis function
                    for (auto k = 0; k < dom_dim; k++)                                          // for all dims
                    {
                        T u = input.params->param_grid[k][dom_iter.idx_dim(k)];                 // parameter of current input point
                        T B = mfa_data.OneBasisFun(k, u, local_knots[k]);                       // basis function
                        if (Ncons(dom_iter.cur_iter(), i) == -1.0)                              // unassigned so far
                            Ncons(dom_iter.cur_iter(), i) = B;
                        else
                            Ncons(dom_iter.cur_iter(), i) *= B;

                    }           // for all dims

                    dom_iter.incr_iter();
                }           // domain points iterator

                times[1] += (MPI_Wtime() - t1);             // debug

            }       // for all constraint control points

#endif      // TBB or serial

            // set any unassigned values in Ncons to 0
            for (auto i = 0; i < Ncons.rows(); i++)
            {
                for (auto j = 0; j < Ncons.cols(); j++)
                    if (Ncons(i, j) == -1.0)
                        Ncons(i, j) = 0.0;
            }
        }

#elif defined MFA_OVERLAYS

        // local knot vectors (in parameter space) of the basis functions of the constraint control points
        // depend only on the anchors and the t-mesh, so computed once per tensor and reused for all curves
        // helper function for ConsCtrlPtMat
        void ConsLocalKnots(const vector<vector<KnotIdx>>&  anchors,        // anchors of constraint control points
                            vector<vector<vector<T>>>&      cons_knots)     // (output) local knots [control point][dim][p + 2]
        {
            cons_knots.resize(anchors.size());
            vector<vector<KnotIdx>> local_knot_idxs(dom_dim);               // local knot indices
            for (auto i = 0; i < anchors.size(); i++)
            {
                mfa_data.tmesh.knot_intersections(anchors[i], local_knot_idxs);
                cons_knots[i].resize(dom_dim);
                for (auto k = 0; k < dom_dim; k++)
                {
                    cons_knots[i][k].resize(local_knot_idxs[k].size());
                    for (auto n = 0; n < local_knot_idxs[k].size(); n++)
                        cons_knots[i][k][n] = mfa_data.tmesh.all_knots[k][local_knot_idxs[k][n]];
                }
            }
        }

        // constraint control points matrix of basis functions
        // Ncons needs to be sized correctly by caller
        // a constraint control point (column) is skipped only if the support of its basis function does not overlap the
        // parameter range of the input points in some dimension
        // helper function for EncodeTensorLocalUnified and EncodeTensorLocalSeparable
        void ConsCtrlPtMat(TensorIdx                        t_idx,          // tensor being decoded
                           VectorXi&                        ndom_pts,       // number of relevant input points in each dim
                           VectorXi&                        dom_starts,     // starting offsets of relevant input points in each dim
                           const vector<vector<vector<T>>>& cons_knots,     // local knots of constraint control points, from ConsLocalKnots
                           MatrixX<T>&                      Ncons,          // (output) matrix of constraint control points basis functions, allocated by caller
                           std::vector<double>&             times)          // timing (for debugging) allocated and initialized by caller
        {
            auto& t = mfa_data.tmesh.tensor_prods[t_idx];                                   // current tensor product

            Ncons = MatrixX<T>::Constant(Ncons.rows(), Ncons.cols(), -1);                   // basis functions, -1 means unassigned so far

            // iterator over input points
            VolIterator dom_iter(ndom_pts, dom_starts, input.ndom_pts());

            // params of starting and ending input points
            VectorXi start_ijk(dom_dim), end_ijk(dom_dim);                                  // ijk of start and end input points of curve
            dom_iter.idx_ijk(0, start_ijk);
            dom_iter.idx_ijk(dom_iter.tot_iters() - 1, end_ijk);
            VectorX<T> start_params(dom_dim), end_params(dom_dim);                          // params of start and end input points of curve
            for (auto i = 0 ; i < dom_dim; i++)
            {
                start_params[i] = input.params->param_grid[i][start_ijk(i)];
                end_params[i]   = input.params->param_grid[i][end_ijk(i)];
            }

            // whether the support of the basis function of a constraint control point misses the input points
            auto skip_col = [&](const vector<vector<T>>& loc_knots) -> bool
            {
                for (auto k = 0; k < dom_dim; k++)
                {
                    if (loc_knots[k].back() < start_params(k) || loc_knots[k].front() > end_params(k))
                        return true;
                }
                return false;
            };

// #if 0   // debug: disable TBB to investigate timing in serial, re-enable TBB when done

#ifdef MFA_TBB  // TBB

            enumerable_thread_specific<VectorXi>                thread_dom_ijk(dom_dim);            // multidim index of domain point
            static affinity_partitioner                         ap;
            parallel_for (blocked_range2d<size_t>(0, Ncons.rows(), 0, Ncons.cols()), [&] (blocked_range2d<size_t>& r)
            {
                for (auto i = r.cols().begin(); i < r.cols().end(); i++)
                {
                    // local knot vector
                    const vector<vector<T>>& loc_knots = cons_knots[i];

                    // skip control point if the support of its basis function does not overlap the input points
                    if (skip_col(loc_knots))
                        continue;

                    for (auto j = r.rows().begin(); j < r.rows().end(); j++)
                    {
                        dom_iter.idx_ijk(j, thread_dom_ijk.local());                        // ijk of domain point

                        // only compute rows (input points) within (p + 2) / 2 of tensor edge
                        bool keep = false;
                        for (auto k = 0; k < dom_dim; k++)                                  // for all dims
                        {
                            // min edge
                            if (thread_dom_ijk.local()(k) <= mfa_data.tmesh.all_knot_param_idxs[k][t.knot_mins[k] + (mfa_data.p(k) + 2) / 2])
                                keep = true;
                            // max edge
                            else if (thread_dom_ijk.local()(k) >= mfa_data.tmesh.all_knot_param_idxs[k][t.knot_maxs[k] - (mfa_data.p(k) + 2) / 2])
                                keep = true;
                        }
                        if (!keep)
                            continue;

                        // compute basis function
                        for (auto k = 0; k < dom_dim; k++)
                        {
                            T u = input.params->param_grid[k][thread_dom_ijk.local()(k)];       // parameter of current input point
                            T B = mfa_data.OneBasisFun(k, u, loc_knots[k]);                     // basis function
                            if (Ncons(j, i) == -1.0)                                            // unassigned so far
                                Ncons(j, i) = B;
                            else
                                Ncons(j, i) *= B;
                        }
                    }       // for blocked range rows
                }       // for blocked range cols
            }, ap); // parallel for

#else       // serial

            for (auto i = 0; i < Ncons.cols(); i++)                                             // for all constraint control points
            {
                // local knot vector
                const vector<vector<T>>& loc_knots = cons_knots[i];

                // skip control point if the support of its basis function does not overlap the input points
                if (skip_col(loc_knots))
                    continue;

                // iterator over input points
                double t1 = MPI_Wtime();                    // debug
                dom_iter.reset();

                while (!dom_iter.done())
                {
                    // check if input point is within (p + 2) / 2 of tensor edge
                    bool keep = false;
                    for (auto k = 0; k < dom_dim; k++)                                          // for all dims
                    {
                        // min edge
                        if (dom_iter.idx_dim(k) <= mfa_data.tmesh.all_knot_param_idxs[k][t.knot_mins[k] + (mfa_data.p(k) + 2) / 2])
                            keep = true;
                        // max edge
                        else if (dom_iter.idx_dim(k) >= mfa_data.tmesh.all_knot_param_idxs[k][t.knot_maxs[k] - (mfa_data.p(k) + 2) / 2])
                            keep = true;
                    }
                    if (!keep)
                    {
                        dom_iter.incr_iter();
                        continue;
                    }

                    // compute basis function
                    for (auto k = 0; k < dom_dim; k++)                                          // for all dims
                    {
                        T u = input.params->param_grid[k][dom_iter.idx_dim(k)];                 // parameter of current input point
                        T B = mfa_data.OneBasisFun(k, u, loc_knots[k]);                         // basis function
                        if (Ncons(dom_iter.cur_iter(), i) == -1.0)                              // unassigned so far
                            Ncons(dom_iter.cur_iter(), i) = B;
                        else
                            Ncons(dom_iter.cur_iter(), i) *= B;

                    }           // for all dims

                    dom_iter.incr_iter();
                }           // domain points iterator

                times[1] += (MPI_Wtime() - t1);             // debug

            }       // for all constraint control points

#endif      // TBB or serial

            // set any unassigned values in Ncons to 0
            for (auto i = 0; i < Ncons.rows(); i++)
            {
                for (auto j = 0; j < Ncons.cols(); j++)
                    if (Ncons(i, j) == -1.0)
                        Ncons(i, j) = 0.0;
            }
        }

#ifdef MFA_SPARSE_CONS

#ifdef MFA_FACTOR_CONS

        // 1-d basis functions of all constraint control points at all input points of the tensor, in each dim
        // tables[k](i, c) = basis function of constraint control point c in dim k at input point index dom_starts(k) + i
        // computed once per tensor and reused for all curves (see MFA_FACTOR_CONS in mfa.hpp)
        // helper function for EncodeTensorLocalSeparable
        void ConsBasisTables(const VectorXi&                  ndom_pts,       // number of input points of the tensor in each dim
                             const VectorXi&                  dom_starts,     // starting offsets of input points of the tensor in each dim
                             const vector<vector<vector<T>>>& cons_knots,     // local knots of constraint control points, from ConsLocalKnots
                             vector<MatrixX<T>>&              tables)         // (output) 1-d basis functions in each dim
        {
            tables.resize(dom_dim);
            for (auto k = 0; k < dom_dim; k++)
                tables[k].resize(ndom_pts(k), cons_knots.size());

#ifdef MFA_TBB
            parallel_for (blocked_range<size_t>(0, cons_knots.size()), [&] (blocked_range<size_t>& r)
            {
                vector<T> scratch(mfa_data.p.maxCoeff() + 1);
                for (auto c = r.begin(); c < r.end(); c++)
#else
                vector<T> scratch(mfa_data.p.maxCoeff() + 1);
                for (auto c = 0; c < cons_knots.size(); c++)
#endif
                {
                    for (auto k = 0; k < dom_dim; k++)
                    {
                        const vector<T>& U = cons_knots[c][k];
                        for (auto i = 0; i < ndom_pts(k); i++)
                        {
                            T u = input.params->param_grid[k][dom_starts(k) + i];
                            tables[k](i, c) = mfa_data.OneBasisFun(k, u, U.data(), scratch.data());
                        }
                    }
                }
#ifdef MFA_TBB
            });
#endif
        }

#endif  // MFA_FACTOR_CONS

        // indices of the constraint control points whose basis function support overlaps the parameter range
        // of the given input points in all dims (the remaining constraint columns of Ncons are identically zero)
        // helper function for EncodeTensorLocalSeparable (see MFA_SPARSE_CONS in mfa.hpp)
        void ActiveConsCols(const VectorXi&                  ndom_pts,       // number of relevant input points in each dim
                            const VectorXi&                  dom_starts,     // starting offsets of relevant input points in each dim
                            const vector<vector<vector<T>>>& cons_knots,     // local knots of constraint control points, from ConsLocalKnots
                            vector<int>&                     active)         // (output) indices of active constraint control points
        {
            active.clear();
            for (auto i = 0; i < cons_knots.size(); i++)
            {
                bool skip = false;
                for (auto k = 0; k < dom_dim; k++)
                {
                    T start_param   = input.params->param_grid[k][dom_starts(k)];
                    T end_param     = input.params->param_grid[k][dom_starts(k) + ndom_pts(k) - 1];
                    if (cons_knots[i][k].back() < start_param || cons_knots[i][k].front() > end_param)
                    {
                        skip = true;
                        break;
                    }
                }
                if (!skip)
                    active.push_back(i);
            }
        }

#ifdef MFA_ACTIVE_CONS_GRID

        // active constraint control points of all dim-0 curves of a tensor, precomputed once per tensor
        // a dim-0 curve covers the fixed input point range [start0, start0 + npts0) in dim 0 and a single input point in
        // each higher dim, so the curves for which a constraint control point is active form a box of input point indices
        // cell lists are in ascending constraint order, identical to ActiveConsCols (see MFA_ACTIVE_CONS_GRID in mfa.hpp)
        struct ActiveConsGrid
        {
            bool                valid = false;
            int                 start0, npts0;      // dim-0 input point range of the curves
            VectorXi            starts, sizes;      // input point range of the grid in each dim (dim 0 unused)
            vector<size_t>      offsets;            // CSR offsets into cols for each cell
            vector<int>         cols;               // active constraint control points of all cells

            // index of the cell of a curve, or -1 if the curve is not covered by the grid
            long cell(const VectorXi& ncurve_pts, const VectorXi& start_ijk) const
            {
                if (!valid || start_ijk(0) != start0 || ncurve_pts(0) != npts0)
                    return -1;
                long idx = 0;
                for (int k = starts.size() - 1; k >= 1; k--)
                {
                    if (ncurve_pts(k) != 1 || start_ijk(k) < starts(k) || start_ijk(k) >= starts(k) + sizes(k))
                        return -1;
                    idx = idx * sizes(k) + (start_ijk(k) - starts(k));
                }
                return idx;
            }
        };

        // builds the active constraint grid for the dim-0 curves of a tensor
        // helper function for EncodeTensorLocalSeparable
        void BuildActiveConsGrid(const VectorXi&                  ncurve_pts,     // number of input points of a curve in each dim
                                 const VectorXi&                  start_ijk,      // starting input point of a curve (dim-0 entry used)
                                 const VectorXi&                  ndom_pts,       // number of input points of the tensor in each dim
                                 const VectorXi&                  dom_starts,     // starting offsets of input points of the tensor in each dim
                                 const vector<vector<vector<T>>>& cons_knots,     // local knots of constraint control points, from ConsLocalKnots
                                 ActiveConsGrid&                  grid)           // (output) grid
        {
            grid.valid  = true;
            grid.start0 = start_ijk(0);
            grid.npts0  = ncurve_pts(0);
            grid.starts = dom_starts;
            grid.sizes  = ndom_pts;

            size_t ncells = 1;
            for (auto k = 1; k < dom_dim; k++)
                ncells *= ndom_pts(k);

            // index box of each constraint control point in the higher dims (empty if inactive for all curves)
            // same test as ActiveConsCols: active iff front <= param and back >= param in every higher dim,
            // and the support overlaps [start param, end param] of the curve in dim 0
            const vector<T>& p0 = input.params->param_grid[0];
            T start_param0      = p0[grid.start0];
            T end_param0        = p0[grid.start0 + grid.npts0 - 1];
            size_t ncons        = cons_knots.size();
            vector<int> lo(ncons * dom_dim), hi(ncons * dom_dim);
            vector<bool> any(ncons, false);
            for (auto c = 0; c < ncons; c++)
            {
                if (cons_knots[c][0].back() < start_param0 || cons_knots[c][0].front() > end_param0)
                    continue;
                bool empty = false;
                for (auto k = 1; k < dom_dim; k++)
                {
                    const vector<T>& pk = input.params->param_grid[k];
                    auto first  = pk.begin() + dom_starts(k);
                    auto last   = first + ndom_pts(k);
                    int l = std::lower_bound(first, last, cons_knots[c][k].front()) - pk.begin();  // first param >= front
                    int h = std::upper_bound(first, last, cons_knots[c][k].back()) - pk.begin();   // first param > back
                    if (l >= h)
                    {
                        empty = true;
                        break;
                    }
                    lo[c * dom_dim + k] = l - dom_starts(k);
                    hi[c * dom_dim + k] = h - dom_starts(k);
                }
                any[c] = !empty;
            }

            // visit the cells of the box of a constraint control point
            auto for_box = [&](int c, auto&& f)
            {
                vector<int> ijk(dom_dim);
                for (auto k = 1; k < dom_dim; k++)
                    ijk[k] = lo[c * dom_dim + k];
                while (true)
                {
                    long idx = 0;
                    for (int k = dom_dim - 1; k >= 1; k--)
                        idx = idx * ndom_pts(k) + ijk[k];
                    f(idx);
                    int k = 1;
                    for (; k < dom_dim; k++)
                    {
                        if (++ijk[k] < hi[c * dom_dim + k])
                            break;
                        ijk[k] = lo[c * dom_dim + k];
                    }
                    if (k == dom_dim)
                        break;
                }
            };

            // CSR in two passes, constraints in ascending order
            vector<size_t> counts(ncells + 1, 0);
            for (auto c = 0; c < ncons; c++)
                if (any[c])
                    for_box(c, [&](long idx) { counts[idx + 1]++; });
            for (size_t i = 0; i < ncells; i++)
                counts[i + 1] += counts[i];
            grid.offsets = counts;
            grid.cols.resize(counts[ncells]);
            for (auto c = 0; c < ncons; c++)
                if (any[c])
                    for_box(c, [&](long idx) { grid.cols[counts[idx]++] = c; });
        }

#endif  // MFA_ACTIVE_CONS_GRID

        // constraint control points matrix of basis functions for the active constraint control points only
        // same values as the corresponding columns of ConsCtrlPtMat
        // Ncons is resized to ndom_pts.prod() x active.size()
        // helper function for EncodeTensorLocalSeparable (see MFA_SPARSE_CONS in mfa.hpp)
        void ConsCtrlPtMatActive(TensorIdx                        t_idx,          // tensor being decoded
                                 const VectorXi&                  ndom_pts,       // number of relevant input points in each dim
                                 const VectorXi&                  dom_starts,     // starting offsets of relevant input points in each dim
                                 const vector<vector<vector<T>>>& cons_knots,     // local knots of constraint control points, from ConsLocalKnots
                                 const vector<int>&               active,         // indices of active constraint control points
                                 MatrixX<T>&                      Ncons,          // (output) matrix of constraint basis functions
                                 const vector<MatrixX<T>>*        tables = NULL,  // (optional) 1-d basis tables from ConsBasisTables
                                 const VectorXi*                  tab_starts = NULL) // starting offsets of input points of the tables
        {
            auto& t     = mfa_data.tmesh.tensor_prods[t_idx];                       // current tensor product
            auto& tmesh = mfa_data.tmesh;

            VolIterator dom_iter(ndom_pts, dom_starts, input.ndom_pts());           // iterator over input points
            Ncons = MatrixX<T>::Zero(dom_iter.tot_iters(), active.size());

            // whether the input point is within (p + 2) / 2 of tensor edge in some dim
            auto keep_row = [&](const VectorXi& ijk) -> bool
            {
                for (auto k = 0; k < dom_dim; k++)
                {
                    if (ijk(k) <= tmesh.all_knot_param_idxs[k][t.knot_mins[k] + (mfa_data.p(k) + 2) / 2])
                        return true;
                    else if (ijk(k) >= tmesh.all_knot_param_idxs[k][t.knot_maxs[k] - (mfa_data.p(k) + 2) / 2])
                        return true;
                }
                return false;
            };

            // basis function of the constraint control point at the input point
            auto basis = [&](const vector<vector<T>>& loc_knots, const VectorXi& ijk) -> T
            {
                T N = mfa_data.OneBasisFun(0, input.params->param_grid[0][ijk(0)], loc_knots[0]);
                for (auto k = 1; k < dom_dim; k++)
                    N *= mfa_data.OneBasisFun(k, input.params->param_grid[k][ijk(k)], loc_knots[k]);
                return N;
            };

#ifdef MFA_FACTOR_CONS

            // same values (and same order of multiplication) as basis(), looked up in the precomputed 1-d tables
            // (see MFA_FACTOR_CONS in mfa.hpp)
            if (tables)
            {
                const vector<MatrixX<T>>&   tab = *tables;
                const VectorXi&             ts  = *tab_starts;
                VectorXi ijk(dom_dim);
                for (auto j = 0; j < Ncons.rows(); j++)
                {
                    dom_iter.idx_ijk(j, ijk);
                    if (!keep_row(ijk))
                        continue;
                    for (auto c = 0; c < Ncons.cols(); c++)
                    {
                        int col = active[c];
                        T N = tab[0](ijk(0) - ts(0), col);
                        for (auto k = 1; k < dom_dim; k++)
                            N *= tab[k](ijk(k) - ts(k), col);
                        Ncons(j, c) = N;
                    }
                }
                return;
            }

#endif  // MFA_FACTOR_CONS

#ifdef MFA_TBB

            enumerable_thread_specific<VectorXi>    thread_dom_ijk(dom_dim);         // multidim index of domain point
            parallel_for (blocked_range2d<size_t>(0, Ncons.rows(), 0, Ncons.cols()), [&] (blocked_range2d<size_t>& r)
            {
                VectorXi& ijk = thread_dom_ijk.local();
                for (auto j = r.rows().begin(); j < r.rows().end(); j++)
                {
                    dom_iter.idx_ijk(j, ijk);
                    if (!keep_row(ijk))
                        continue;
                    for (auto c = r.cols().begin(); c < r.cols().end(); c++)
                        Ncons(j, c) = basis(cons_knots[active[c]], ijk);
                }
            });

#else

            VectorXi ijk(dom_dim);
            for (auto j = 0; j < Ncons.rows(); j++)
            {
                dom_iter.idx_ijk(j, ijk);
                if (!keep_row(ijk))
                    continue;
                for (auto c = 0; c < Ncons.cols(); c++)
                    Ncons(j, c) = basis(cons_knots[active[c]], ijk);
            }

#endif
        }

#endif  // MFA_SPARSE_CONS

#endif

        // encodes the control points for one tensor product of a tmesh
        // takes a subset of input points from the global domain, covered by basis functions of this tensor product
        // solves all dimensions together (not separably)
        // does not encode weights for now
        // latest linear constrained formulation as proposed by David Lenz (see wiki/notes/linear-constrained-fit.pdf)
        void EncodeTensorLocalUnified(
                TensorIdx                 t_idx,                  // index of tensor product being encoded
                bool                      weighted = true)        // solve for and use weights
        {
            // debug
            bool debug = false;

            // additional constraints
            // it turns out these don't change anything, leave set to 0
            int extra_cons = 0;

            // timing
            double setup_time   = MPI_Wtime();
            double q_time       = MPI_Wtime();
            fmt::print(stderr, "\nSetting up...\n");

            TensorProduct<T>& t = mfa_data.tmesh.tensor_prods[t_idx];                               // current tensor product
            int pt_dim = mfa_data.max_dim - mfa_data.min_dim + 1;                                   // control point dimensionality

            // get input domain points covered by the tensor and the constraints
            vector<size_t> start_idxs(mfa_data.dom_dim);
            vector<size_t> end_idxs(mfa_data.dom_dim);
#if defined(MFA_TMESH)
            mfa_data.tmesh.domain_pts(t_idx, input.params->param_grid, true, extra_cons, start_idxs, end_idxs);
#elif defined(MFA_OVERLAYS)
            mfa_data.tmesh.domain_pts(t_idx, input.params->param_grid, start_idxs, end_idxs);
#endif

            // Q matrix of relevant input domain points
            VectorXi ndom_pts(dom_dim);
            VectorXi dom_starts(dom_dim);
            for (auto k = 0; k < dom_dim; k++)
            {
                ndom_pts(k)     = end_idxs[k] - start_idxs[k] + 1;
                dom_starts(k)   = start_idxs[k];                                                    // need Eigen vector from STL vector
            }
            MatrixX<T> Q(ndom_pts.prod(), pt_dim);
            VolIterator dom_iter(ndom_pts, dom_starts, input.ndom_pts());
            while (!dom_iter.done())
            {
                Q.block(dom_iter.cur_iter(), 0, 1, pt_dim) =
                    input.domain.block(dom_iter.sub_full_idx(dom_iter.cur_iter()), mfa_data.min_dim, 1, pt_dim);
                dom_iter.incr_iter();
            }

            // resize control points and weights in case number of control points changed
            t.ctrl_pts.resize(t.nctrl_pts.prod(), pt_dim);
            t.weights.resize(t.ctrl_pts.rows());
            t.weights = VectorX<T>::Ones(t.weights.size());                                         // linear solve does not solve for weights; set to 1

            // timing
            q_time                  = MPI_Wtime() - q_time;
            double free_time        = MPI_Wtime();

            // matrix of free control point basis functions

            // a dense matrix copied to a sparse matrix just prior to solving
            // To fill sparse matrix directly, skipping dense matrix, we would need to use row-major order
            // to do row-sum normalization efficiently later. However, row-major is 2X slower to fill
            // and 3-4X slower to solve than column-major. Hence, for now, we fill a dense matrix,
            // do the row normalization, then copy dense matrix to column-major sparse matrix just before solving.

            MatrixX<T> Nfree;
            int max_nnz_col = FreeCtrlPtMat(t_idx, ndom_pts, dom_starts, Nfree);                    // returns max num nonzeros in any column

            // timing
            free_time           = MPI_Wtime() - free_time;
            double cons_time    = MPI_Wtime();

            // find constraint control points and their anchors
            MatrixX<T>                  Pcons;                                                      // constraint control points
            vector<vector<KnotIdx>>     anchors;                                                    // corresponding anchors
            vector<TensorIdx>           t_idx_anchors;                                              // tensors containing corresponding anchors

#ifndef MFA_NO_CONSTRAINTS      // for debugging can disable constraints; normally not used

#if defined(MFA_TMESH)
            LocalSolveAllConstraints(t, Pcons, anchors, t_idx_anchors);
#elif defined(MFA_OVERLAYS)
            LocalSolveOverlaysConstraints(t_idx, Pcons, anchors, t_idx_anchors);
#endif

#endif

            MatrixX<T> Ncons = MatrixX<T>::Constant(Q.rows(), Pcons.rows(), -1);                    // basis functions, -1 means unassigned so far
            if (Pcons.rows())
            {
#if defined(MFA_TMESH)
                ConsCtrlPtMat(t_idx, ndom_pts, dom_starts, anchors, t_idx_anchors, Ncons);
#elif defined(MFA_OVERLAYS)
                std::vector<double> cons_detail_times(5, 0);                                        // timing (debug), required by ConsCtrlPtMat
                vector<vector<vector<T>>> cons_knots;                                               // local knots of constraint control points
                ConsLocalKnots(anchors, cons_knots);
                ConsCtrlPtMat(t_idx, ndom_pts, dom_starts, cons_knots, Ncons, cons_detail_times);
#endif
            }

            // timing
            cons_time           = MPI_Wtime() - cons_time;

            // normalize Nfree and Ncons such that the row sum of Nfree + Ncons = 1.0
            double norm_time    = MPI_Wtime();              // timing

#ifdef MFA_TBB

            static affinity_partitioner ap;
            parallel_for (blocked_range<size_t>(0, Nfree.rows()), [&] (blocked_range<size_t>& r)
            {
            for (auto i = r.begin(); i < r.end(); i++)

#else

            for (auto i = 0; i < Nfree.rows(); i++)

#endif

            {
                bool error = false;
                T sum = Nfree.row(i).sum();
                if (Pcons.rows())
                    sum += Ncons.row(i).sum();

                if (sum > 0.0)
                {
                    Nfree.row(i) /= sum;
                    if (Pcons.rows())
                        Ncons.row(i) /= sum;
                }
                else
                {
                    if (Pcons.rows())
                        fmt::print(stderr, "Warning: EncodeTensorLocalUnified(): row {} Nfree row sum = {} Ncons row sum = {}, Nfree + Ncons row sum = {}. This should not happen.\n",
                            i, Nfree.row(i).sum(), Ncons.row(i).sum(), sum);
                    else
                        fmt::print(stderr, "Warning: EncodeTensorLocalUnified(): row {} Nfree row sum = {}. This should not happen.\n",
                            i, sum);
                    error = true;
                }
                if (error)
                {
                    VectorXi ijk(dom_dim);
                    dom_iter.idx_ijk(i, ijk);
                    fmt::print(stderr, "ijk = [{}]\n", fmt::join(ijk, " "));
                    fmt::print(stderr, "params = [ ");
                    for (auto k = 0; k < dom_dim; k++)
                        fmt::print(stderr, "{} ", input.params->param_grid[k][ijk(k)]);
                    fmt::print(stderr, "]\n");
                }
            }

#ifdef MFA_TBB

            }, ap);

#endif

            norm_time = MPI_Wtime() - norm_time;                // timing

            // multiply by transpose to make the matrix square and smaller
            double mult_time    = MPI_Wtime();                  // timing
            MatrixX<T> NtNfree  = Nfree.transpose() * Nfree;
            mult_time           = MPI_Wtime() - mult_time;      // timing

// for comparing sparse with dense solve
// #define MFA_DENSE

#ifndef MFA_DENSE

            // compute max nonzero columns in NtNfree
            max_nnz_col = 0;
            for (auto i = 0; i < NtNfree.rows(); i++)
            {
                int nnz_col = 0;
                for (auto j = 0; j < NtNfree.cols(); j++)
                {
                    if (NtNfree(i, j) != 0.0)
                        nnz_col++;
                }
                if (nnz_col > max_nnz_col)
                    max_nnz_col = nnz_col;
            }

            // copy from dense to sparse
            SparseMatrixX<T> NtNfree_sparse(NtNfree.rows(), NtNfree.cols());
            NtNfree_sparse.reserve(VectorXi::Constant(NtNfree.cols(), max_nnz_col));
            for (auto i = 0; i < NtNfree.rows(); i++)
            {
                for (auto j = 0; j < NtNfree.cols(); j++)
                {
                    if (NtNfree(i, j) != 0.0)
                        NtNfree_sparse.insert(i, j) = NtNfree(i,j);
                }
            }
            NtNfree_sparse.makeCompressed();

#endif

            // timing
            double r_time       = MPI_Wtime();

            // R is the right hand side needed for solving N * P = R
            MatrixX<T> R = Q;
            if (Pcons.rows())
                R -= Ncons * Pcons;

            // timing
            r_time                  = MPI_Wtime() - r_time;
            setup_time              = MPI_Wtime() - setup_time;

            fmt::print(stderr, "Solving...\n");

            // for debugging, compute condition number of NtNfree
            // unfortunately SVD takes too long when the matrix is ill-conditioned
            // ref: https://forum.kde.org/viewtopic.php?f=74&t=117430
//             Eigen::JacobiSVD<Eigen::MatrixXd> svd(NtNfree);
//             double cond = svd.singularValues()(0) / svd.singularValues()(svd.singularValues().size()-1);
//             fmt::print(stderr, "NtNfree has condition number {}\n", cond);


#ifdef MFA_DENSE    // dense solve

            double dense_solve_time = MPI_Wtime();                  // timing
            t.ctrl_pts = (Nfree.transpose() * Nfree).ldlt().solve(Nfree.transpose() * R);
            dense_solve_time = MPI_Wtime() - dense_solve_time;

#else               // sparse solve

            double sparse_solve_time    = MPI_Wtime();              // timing

            Eigen::SparseQR<SparseMatrixX<T>, Eigen::COLAMDOrdering<int>>  solver;

            // TODO: iterative least squares conjugate gradient is faster but sometimes fails
            // NtN not necessarily symmetric positive definite?
//             Eigen::LeastSquaresConjugateGradient<SparseMatrixX<T>>  solver;

            solver.compute(NtNfree_sparse);

            if (solver.info() != Eigen::Success)
            {
                fmt::print(stderr, "ERROR: Matrix decomposition failed in EncodeTensorLocalUnified()\n");
                abort();
            }

            t.ctrl_pts = solver.solve(Nfree.transpose() * R);
            if (solver.info() != Eigen::Success)
            {
                fmt::print(stderr, "ERROR: Least-squares solve failed in EncodeTensorLocalUnified()\n");
                abort();
            }

            sparse_solve_time = MPI_Wtime() - sparse_solve_time;

#endif

            // timing
            fmt::print(stderr, "EncodeTensorLocalUnified() timing:\n");
            fmt::print(stderr, "setup time: {} s.\n", setup_time);
            fmt::print(stderr, "    = free time {} + cons time {} + mult time {} s.\n",
                    free_time, cons_time, mult_time);
//             fmt::print(stderr, "    = q time {} + free time {} + cons time {} + norm time {} + mult time {} r time {} s.\n",
//                     q_time, free_time, cons_time, norm_time, mult_time, r_time);
//             fmt::print(stderr, "free_time {} = free_iter_time {} + dom_iter_time {} s.\n",
//                     free_time, free_iter_time, dom_iter_time);

#ifdef MFA_DENSE
            fmt::print(stderr, "dense_solve time: {} s.\n", dense_solve_time);
#else
            fmt::print(stderr, "sparse_solve time: {} s.\n", sparse_solve_time);
#endif

            // debug: check relative error of solution
            double relative_error = (Nfree * t.ctrl_pts - R).norm() / R.norm(); // norm() is L2 norm
            fmt::print(stderr, "DEBUG: EncodeTensorLocalUnified(): The relative error is {}\n", relative_error);
        }

#if defined MFA_TMESH

        // encodes the control points for one tensor product of a tmesh
        // tmesh version
        // takes a subset of input points from the global domain, covered by basis functions of this tensor product
        // solves dimensions separably
        // does not encode weights for now
        // linear constrained formulation as proposed by David Lenz (see wiki/notes/linear-constrained-fit.pdf)
        void EncodeTensorLocalSeparable(
                TensorIdx                 t_idx,                  // index of tensor product being encoded
                bool                      weighted = true)        // solve for and use weights
        {
            // additional constraints
            // it turns out these don't change anything, leave set to 0
            int extra_cons = 0;

            double t0 = MPI_Wtime();

            // typing shortcuts
            auto& tmesh         = mfa_data.tmesh;
            auto& tensor_prods  = tmesh.tensor_prods;

            auto& t = tensor_prods[t_idx];                                                          // current tensor product
            int pt_dim = mfa_data.max_dim - mfa_data.min_dim + 1;                                   // control point dimensionality

            // get input domain points covered by the tensor, including constraints
            vector<size_t> start_idxs(dom_dim);                                                     // start of input points including constraints
            vector<size_t> end_idxs(dom_dim);                                                       // end of input points including constraints

            // not clear why tmesh was run without input points covering constraints, but it was
            // some kind of hack to improve fitting accuracy
            mfa_data.tmesh.domain_pts(t_idx, input.params->param_grid, false, extra_cons, start_idxs, end_idxs); // false: do not extend to cover constraints

            // relevant input domain points covering constraints
            VectorXi ndom_pts(dom_dim);
            VectorXi dom_starts(dom_dim);
            for (auto k = 0; k < dom_dim; k++)
            {
                ndom_pts(k)     = end_idxs[k] - start_idxs[k] + 1;
                dom_starts(k)   = start_idxs[k];                                                    // need Eigen vector from STL vector
            }

            // resize control points and weights in case number of control points changed
            t.ctrl_pts.resize(t.nctrl_pts.prod(), pt_dim);
            t.weights.resize(t.ctrl_pts.rows());
            t.weights = VectorX<T>::Ones(t.weights.size());                                         // linear solve does not solve for weights; set to 1

            // max size of input point matrices is the product of the max of input points and control points in each dim
            size_t max_npts = 1;
            for (auto k = 0; k < dom_dim; k++)
                max_npts *= std::max(ndom_pts(k), t.nctrl_pts(k));

            // two matrices of input points for subsequent dimensions after dimension 0, which draws directly from input domain
            // input points cover constraints as well as free control point basis functions
            // (double buffering output control points to input points)
            MatrixX<T> Q(max_npts, pt_dim);
            MatrixX<T> Q1(max_npts, pt_dim);

            // number of output points in current dimension and number of input points of next dimension
            VectorXi npts = ndom_pts;
            npts(0) = t.nctrl_pts(0);

            // input and output number of points
            VectorXi nin_pts    = ndom_pts;
            VectorXi nout_pts   = npts;
            VectorXi in_starts  = dom_starts;
            VectorXi in_all_pts = input.ndom_pts();
            VectorXi start_ijk  = in_starts;

            // timing
            double free_time    = 0.0;
            double cons_time    = 0.0;
            double norm_time    = 0.0;
            double solve_time   = 0.0;
            std::vector<double> cons_detail_times(5, 0);       // detailed breakdown of cons_time (debug)

            for (auto dim = 0; dim < dom_dim; dim++)                                                // for all domain dimensions
            {
                MatrixX<T> R(nin_pts(dim), pt_dim);                                                 // RHS for solving N * P = R

                VolIterator     in_iter(nin_pts, in_starts, in_all_pts);                            // volume of current input points
                VolIterator     out_iter(nout_pts);                                                 // volume of current output points
                SliceIterator   in_slice_iter(in_iter, dim);                                        // slice of the input points volume missing current dim
                SliceIterator   out_slice_iter(out_iter, dim);                                      // slice of the output points volume missing current dim

                // allocate matrices of free and constraint control points and constraint basis functions
                MatrixX<T>  Nfree(nin_pts(dim), t.nctrl_pts(dim));
                ConsType    cons_type;                                                              // none, left, right, both
                MatrixX<T>  Ncons;
                MatrixX<T>  Pcons;
                MatrixX<T>  P(t.nctrl_pts(dim), pt_dim);

#ifdef MFA_NO_CONSTRAINTS

                cons_type = ConsType::MFA_NO_CONSTRAINT;
                int ncons = 0;

#else       // MFA_NO_CONSTRAINTS

                int ncons = mfa_data.p(dim) + extra_cons;

                if (t.knot_mins[dim] == 0 && t.knot_maxs[dim] == tmesh.all_knots[dim].size() - 1)
                    cons_type = ConsType::MFA_NO_CONSTRAINT;

                vector<TensorIdx>       t_idx_anchors;                                                  // tensors containing corresponding anchors
                vector<vector<KnotIdx>> anchors;                                                        // corresponding anchors
                VectorXi                ncurve_pts = ndom_pts;

                if (dim > 0)
                    cons_type = ConsType::MFA_NO_CONSTRAINT;
                else if (dim == 0 && t.knot_mins[dim] == 0)
                    cons_type   = ConsType::MFA_RIGHT_ONLY_CONSTRAINT;
                else if (dim == 0 && t.knot_maxs[dim] == tmesh.all_knots[dim].size() - 1)
                    cons_type   = ConsType::MFA_LEFT_ONLY_CONSTRAINT;
                else if (dim == 0)
                    cons_type   = ConsType::MFA_BOTH_CONSTRAINT;

                if (dim == 0)
                {
                    // fill Pcons
                    LocalSolveAllConstraints(t, Pcons, anchors, t_idx_anchors);

                    // number of input points in one curve
                    for (auto j = 0; j < dom_dim; j++)
                    {
                        if (j != dim)
                            ncurve_pts[j] = 1;
                    }
                }

#endif      // MFA_NO_CONSTRAINTS

                // for all curves in the current dimension
                while (!in_slice_iter.done())                                                       // for all curves
                {

                    CurveIterator   in_curve_iter(in_slice_iter);                                   // one curve of the input points in the current dim
                    start_ijk = in_curve_iter.cur_ijk();
                    // add original input point starting offsets to higher dims start_ijk
                    // but don't offset the previous dims: start_ijk for previous dims refers to control points, not input points
                    if (dim > 0)
                    {
                        for (auto j = dim; j < dom_dim; j++)
                            start_ijk(j) += dom_starts(j);
                    }

                    if (CurveIntersectsTensor(t_idx, dim, nin_pts, start_ijk))
                    {

#if !defined(MFA_NO_CONSTRAINTS)

                        // fill Ncons
                        if (dim == 0 && Pcons.rows())
                        {
                            double t1 = MPI_Wtime();
                            Ncons = MatrixX<T>::Constant(ncurve_pts[0], Pcons.rows(), -1);                    // basis functions, -1 means unassigned so far
                            ConsCtrlPtMat(t_idx, ncurve_pts, start_ijk, anchors, t_idx_anchors, Ncons, cons_detail_times);
                            cons_time += (MPI_Wtime() - t1);
                        }

#endif

                        ComputeCtrlPtCurve(in_curve_iter, t_idx, dim, R, Q, Q1, Nfree, Ncons, Pcons, P,
                                cons_type, nin_pts, start_ijk, ncons, free_time, norm_time, solve_time);
                    }

                    // copy solution to one curve of output points
                    CurveIterator   out_curve_iter(out_slice_iter);                                 // one curve of the output points in the current dim
                    while (!out_curve_iter.done())
                    {
                        if (dim % 2 == 0)
                            Q1.row(out_curve_iter.ijk_idx(out_curve_iter.cur_ijk())) = P.row(out_curve_iter.cur_iter());
                        else
                            Q.row(out_curve_iter.ijk_idx(out_curve_iter.cur_ijk())) = P.row(out_curve_iter.cur_iter());
                        out_curve_iter.incr_iter();
                    }
                    out_slice_iter.incr_iter();
                    in_slice_iter.incr_iter();
                }       // for all curves in current dim

                // adjust input, output numbers of points for next iteration
                nin_pts(dim) = t.nctrl_pts(dim);
                if (dim < dom_dim - 1)
                    nout_pts(dim + 1)   = t.nctrl_pts(dim + 1);
                in_starts   = VectorXi::Zero(dom_dim);                  // subvolume = full volume for later dims
                in_all_pts  = nin_pts;
            }       // for all domain dimensions

            // copy final result back to tensor product
            if (dom_dim % 2 == 0)
                t.ctrl_pts = Q.block(0, 0, t.nctrl_pts.prod(), pt_dim);
            else
                t.ctrl_pts = Q1.block(0, 0, t.nctrl_pts.prod(), pt_dim);

            // timing
//             fmt::print(stderr, "EncodeTensorLocalSeparable() tidx {} time {:.3e} s.:\nfree_time {:.3e} cons_time {:.3e} norm_time {:.3e} solve_time {:.3e}\n",
//                     t_idx, MPI_Wtime() - t0, free_time, cons_time, norm_time, solve_time);
//             fmt::print(stderr, "cons_detail_times [{:.3e}]\n", fmt::join(cons_detail_times, ","));
        }

#elif defined MFA_OVERLAYS

        // encodes the control points for one tensor product of a tmesh
        // overlays version
        // takes a subset of input points from the global domain, covered by basis functions of this tensor product
        // solves dimensions separably
        // does not encode weights for now
        // linear constrained formulation as proposed by David Lenz (see wiki/notes/linear-constrained-fit.pdf)
        void EncodeTensorLocalSeparable(
                TensorIdx                 t_idx,                  // index of tensor product being encoded
                bool                      weighted = true)        // solve for and use weights
        {
            // additional constraints
            // it turns out these don't change anything, leave set to 0
            int extra_cons = 0;

            double t0 = MPI_Wtime();

            // typing shortcuts
            auto& tmesh         = mfa_data.tmesh;
            auto& tensor_prods  = tmesh.tensor_prods;

            auto& t = tensor_prods[t_idx];                                                          // current tensor product
            int pt_dim = mfa_data.max_dim - mfa_data.min_dim + 1;                                   // control point dimensionality

            // get input domain points covered by the tensor, including constraints
            vector<size_t> start_idxs(dom_dim);                                                     // start of input points including constraints
            vector<size_t> end_idxs(dom_dim);                                                       // end of input points including constraints

            // overlays covers constraints with input points, as it should
            mfa_data.tmesh.domain_pts(t_idx, input.params->param_grid, start_idxs, end_idxs);

            // relevant input domain points covering constraints
            VectorXi ndom_pts(dom_dim);
            VectorXi dom_starts(dom_dim);
            for (auto k = 0; k < dom_dim; k++)
            {
                ndom_pts(k)     = end_idxs[k] - start_idxs[k] + 1;
                dom_starts(k)   = start_idxs[k];                                                    // need Eigen vector from STL vector
            }

            // resize control points and weights in case number of control points changed
            t.ctrl_pts.resize(t.nctrl_pts.prod(), pt_dim);
            t.weights.resize(t.ctrl_pts.rows());
            t.weights = VectorX<T>::Ones(t.weights.size());                                         // linear solve does not solve for weights; set to 1

            // max size of input point matrices is the product of the max of input points and control points in each dim
            size_t max_npts = 1;
            for (auto k = 0; k < dom_dim; k++)
                max_npts *= std::max(ndom_pts(k), t.nctrl_pts(k));

            // two matrices of input points for subsequent dimensions after dimension 0, which draws directly from input domain
            // input points cover constraints as well as free control point basis functions
            // (double buffering output control points to input points)
            MatrixX<T> Q(max_npts, pt_dim);
            MatrixX<T> Q1(max_npts, pt_dim);

            // number of output points in current dimension and number of input points of next dimension
            VectorXi npts = ndom_pts;
            npts(0) = t.nctrl_pts(0);

            // input and output number of points
            VectorXi nin_pts    = ndom_pts;
            VectorXi nout_pts   = npts;
            VectorXi in_starts  = dom_starts;
            VectorXi in_all_pts = input.ndom_pts();
            VectorXi start_ijk  = in_starts;

            // timing
            double free_time    = 0.0;
            double cons_time    = 0.0;
            double norm_time    = 0.0;
            double solve_time   = 0.0;
            std::vector<double> cons_detail_times(5, 0);       // detailed breakdown of cons_time (debug)

            for (auto dim = 0; dim < dom_dim; dim++)                                                // for all domain dimensions
            {
#ifdef MFA_CACHE_FREE
                // fresh cache for each dim of each tensor solve (see MFA_CACHE_FREE in mfa.hpp)
                free_cache.reset();
                cur_free_cache = &free_cache;
#endif
                MatrixX<T> R(nin_pts(dim), pt_dim);                                                 // RHS for solving N * P = R

                VolIterator     in_iter(nin_pts, in_starts, in_all_pts);                            // volume of current input points
                VolIterator     out_iter(nout_pts);                                                 // volume of current output points
                SliceIterator   in_slice_iter(in_iter, dim);                                        // slice of the input points volume missing current dim
                SliceIterator   out_slice_iter(out_iter, dim);                                      // slice of the output points volume missing current dim

                // allocate matrices of free and constraint control points and constraint basis functions
                MatrixX<T>  Nfree(nin_pts(dim), t.nctrl_pts(dim));
                ConsType    cons_type;                                                              // none, left, right, both
                MatrixX<T>  Ncons;
                MatrixX<T>  Pcons;
                MatrixX<T>  P(t.nctrl_pts(dim), pt_dim);

                int ncons = mfa_data.p(dim) + extra_cons;

                if (t.knot_mins[dim] == 0 && t.knot_maxs[dim] == tmesh.all_knots[dim].size() - 1)
                    cons_type = ConsType::MFA_NO_CONSTRAINT;

                vector<TensorIdx>       t_idx_anchors;                                                  // tensors containing corresponding anchors
                vector<vector<KnotIdx>> anchors;                                                        // corresponding anchors
                VectorXi                ncurve_pts = ndom_pts;
                vector<vector<vector<T>>> cons_knots;                                                   // local knots of constraint control points
#ifdef MFA_SPARSE_CONS
                vector<int>             active_cons;                                                    // constraint control points overlapping current curve
                MatrixX<T>              Pcons_active;                                                   // corresponding rows of Pcons
#endif
#if defined(MFA_SPARSE_CONS) && defined(MFA_FACTOR_CONS)
                vector<MatrixX<T>>      cons_tables;                                                    // 1-d constraint basis functions per dim
#endif
#if defined(MFA_SPARSE_CONS) && defined(MFA_ACTIVE_CONS_GRID)
                ActiveConsGrid          cons_grid;                                                      // active constraint control points per dim-0 curve
#endif

                if (dim > 0)
                    cons_type = ConsType::MFA_NO_CONSTRAINT;
                else if (dim == 0 && t.knot_mins[dim] == 0)
                    cons_type   = ConsType::MFA_RIGHT_ONLY_CONSTRAINT;
                else if (dim == 0 && t.knot_maxs[dim] == tmesh.all_knots[dim].size() - 1)
                    cons_type   = ConsType::MFA_LEFT_ONLY_CONSTRAINT;
                else if (dim == 0)
                    cons_type   = ConsType::MFA_BOTH_CONSTRAINT;

                if (dim == 0)
                {
                    // fill Pcons
                    LocalSolveOverlaysConstraints(t_idx, Pcons, anchors, t_idx_anchors);

                    // local knots of constraint control points, same for all curves of this tensor
                    ConsLocalKnots(anchors, cons_knots);
#if defined(MFA_SPARSE_CONS) && defined(MFA_FACTOR_CONS)
                    // 1-d basis functions of constraint control points, same for all curves of this tensor
                    if (Pcons.rows())
                        ConsBasisTables(ndom_pts, dom_starts, cons_knots, cons_tables);
#endif

                    // number of input points in one curve
                    for (auto j = 0; j < dom_dim; j++)
                    {
                        if (j != dim)
                            ncurve_pts[j] = 1;
                    }
                }

                // for all curves in the current dimension
                while (!in_slice_iter.done())                                                       // for all curves
                {

                    CurveIterator   in_curve_iter(in_slice_iter);                                   // one curve of the input points in the current dim
                    start_ijk = in_curve_iter.cur_ijk();
                    // add original input point starting offsets to higher dims start_ijk
                    // but don't offset the previous dims: start_ijk for previous dims refers to control points, not input points
                    if (dim > 0)
                    {
                        for (auto j = dim; j < dom_dim; j++)
                            start_ijk(j) += dom_starts(j);
                    }

                    // solve every curve, including curves in the margin of input points outside the tensor in higher dims
                    // the margin curves are needed as input points in subsequent dims, so they must be solved, not skipped
                    // (FreeCtrlPtCurve clamps the anchor in higher dims to the tensor for margin curves)

                    // fill Ncons
#ifdef MFA_SPARSE_CONS
                    // only the constraint control points whose support overlaps this curve (see MFA_SPARSE_CONS in mfa.hpp)
                    if (dim == 0 && Pcons.rows())
                    {
                        double t1 = MPI_Wtime();
#ifdef MFA_ACTIVE_CONS_GRID
                        // active constraint control points looked up in a per-tensor grid (see MFA_ACTIVE_CONS_GRID in mfa.hpp)
                        if (!cons_grid.valid)
                            BuildActiveConsGrid(ncurve_pts, start_ijk, ndom_pts, dom_starts, cons_knots, cons_grid);
                        long cell = cons_grid.cell(ncurve_pts, start_ijk);
                        if (cell >= 0)
                            active_cons.assign(cons_grid.cols.begin() + cons_grid.offsets[cell],
                                               cons_grid.cols.begin() + cons_grid.offsets[cell + 1]);
                        else
#endif
                        ActiveConsCols(ncurve_pts, start_ijk, cons_knots, active_cons);
                        Pcons_active.resize(active_cons.size(), Pcons.cols());
                        for (auto c = 0; c < active_cons.size(); c++)
                            Pcons_active.row(c) = Pcons.row(active_cons[c]);
#ifdef MFA_FACTOR_CONS
                        ConsCtrlPtMatActive(t_idx, ncurve_pts, start_ijk, cons_knots, active_cons, Ncons, &cons_tables, &dom_starts);
#else
                        ConsCtrlPtMatActive(t_idx, ncurve_pts, start_ijk, cons_knots, active_cons, Ncons);
#endif
                        cons_time += (MPI_Wtime() - t1);
                    }

                    ComputeCtrlPtCurve(in_curve_iter, t_idx, dim, R, Q, Q1, Nfree, Ncons, dim == 0 ? Pcons_active : Pcons, P,
                            cons_type, nin_pts, start_ijk, ncons, free_time, norm_time, solve_time);
#else
                    if (dim == 0 && Pcons.rows())
                    {
                        double t1 = MPI_Wtime();
                        Ncons = MatrixX<T>::Constant(ncurve_pts[0], Pcons.rows(), -1);                    // basis functions, -1 means unassigned so far

                        ConsCtrlPtMat(t_idx, ncurve_pts, start_ijk, cons_knots, Ncons, cons_detail_times);
                        cons_time += (MPI_Wtime() - t1);
                    }

                    ComputeCtrlPtCurve(in_curve_iter, t_idx, dim, R, Q, Q1, Nfree, Ncons, Pcons, P,
                            cons_type, nin_pts, start_ijk, ncons, free_time, norm_time, solve_time);
#endif

                    // copy solution to one curve of output points
                    CurveIterator   out_curve_iter(out_slice_iter);                                 // one curve of the output points in the current dim
                    while (!out_curve_iter.done())
                    {
                        if (dim % 2 == 0)
                            Q1.row(out_curve_iter.ijk_idx(out_curve_iter.cur_ijk())) = P.row(out_curve_iter.cur_iter());
                        else
                            Q.row(out_curve_iter.ijk_idx(out_curve_iter.cur_ijk())) = P.row(out_curve_iter.cur_iter());
                        out_curve_iter.incr_iter();
                    }
                    out_slice_iter.incr_iter();
                    in_slice_iter.incr_iter();
                }       // for all curves in current dim

                // adjust input, output numbers of points for next iteration
                nin_pts(dim) = t.nctrl_pts(dim);
                if (dim < dom_dim - 1)
                    nout_pts(dim + 1)   = t.nctrl_pts(dim + 1);
                in_starts   = VectorXi::Zero(dom_dim);                  // subvolume = full volume for later dims
                in_all_pts  = nin_pts;
            }       // for all domain dimensions

#ifdef MFA_CACHE_FREE
            cur_free_cache = NULL;
            free_cache.reset();
#endif

            // copy final result back to tensor product
            if (dom_dim % 2 == 0)
                t.ctrl_pts = Q.block(0, 0, t.nctrl_pts.prod(), pt_dim);
            else
                t.ctrl_pts = Q1.block(0, 0, t.nctrl_pts.prod(), pt_dim);

            // timing
//             fmt::print(stderr, "EncodeTensorLocalSeparable() tidx {} time {:.3e} s.:\nfree_time {:.3e} cons_time {:.3e} norm_time {:.3e} solve_time {:.3e}\n",
//                     t_idx, MPI_Wtime() - t0, free_time, cons_time, norm_time, solve_time);
//             fmt::print(stderr, "cons_detail_times [{:.3e}]\n", fmt::join(cons_detail_times, ","));
        }

#endif  // MFA_OVERLAYS

#endif  // MFA_TMESH or MFA_OVERLAYS

#ifdef MFA_LOW_D

        // original adaptive encoding for first tensor product only
        // older version using 1-d curves for new knots
        void OrigAdaptiveEncode(
                T                   err_limit,              // maximum allowable normalized error
                bool                weighted,               // solve for and use weights
                const VectorX<T>&   extents,                // extents in each dimension, for normalizing error (size 0 means do not normalize)
                int                 max_rounds = 0)         // optional maximum number of rounds
        {
            vector<vector<T>> new_knots;                               // new knots in each dim.

            // debug
            if (verbose >= 2)
            {
                fmt::print(stderr, "Using OrigAdaptiveEncode() w/ 1-d curve knot splitting\n");
            }
            if (verbose >= 3)
            {
#ifdef MFA_CHECK_ALL_CURVES
                fmt::print(stderr, "Checking all curves (slower but more accurate)\n");
#else
                fmt::print(stderr, "Checking a sampling of curves (faster but less accurate)\n");
#endif
            }


            // TODO: use weights for knot insertion
            // for now, weights are only used for final full encode

            // loop until no change in knots
            for (int iter = 0; ; iter++)
            {
                if (max_rounds > 0 && iter >= max_rounds)               // optional cap on number of rounds
                {
                    if (verbose >= 2)
                        fmt::print(stderr, "\nDone; max iterations reached.\n\n");
                    break;
                }

                if (verbose >= 2)
                    fmt::print(stderr, "--- Iteration {} ---\n", iter);

                // low-d w/ splitting spans in the middle
                bool done = OrigNewKnots_curve(new_knots, err_limit, extents, iter);

                // no new knots to be added
                if (done)
                {
                    if (verbose >= 2)
                        fmt::print(stderr, "\nDone; no new knots added.\n\n");
                    break;
                }

                // check if the new knots would make the number of control points >= number of input points in any dim
                done = false;
                for (auto k = 0; k < dom_dim; k++)
                    // hard-coded for first tensor
                    if (input.ndom_pts(k) <= mfa_data.tmesh.tensor_prods[0].nctrl_pts(k) + new_knots[k].size())
                    {
                        done = true;
                        break;
                    }
                if (done)
                {
                    if (verbose >= 2)
                        fmt::print(stderr, "\nDone; control points would outnumber input points.\n\n");
                    break;
                }

                // debug
//                 mfa_data.tmesh.print();
            }

            // final full encoding needed after last knot insertion above
            if (verbose >= 2)
                fmt::print(stderr, "DEBUG: Performing final encoding\n");
            TensorProduct<T>&t = mfa_data.tmesh.tensor_prods[0];        // fixed encode assumes the tmesh has only one tensor product
            Encode(t.nctrl_pts, t.ctrl_pts, t.weights, weighted);
        }

#else       // full-dimensional knot insertion

        // original adaptive encoding for first tensor product only
        // latest version using full knot spans (5/19/21)
        void OrigAdaptiveEncode(
                T                   err_limit,              // maximum allowable normalized error
                bool                weighted,               // solve for and use weights
                const VectorX<T>&   extents,                // extents in each dimension, for normalizing error (size 0 means do not normalize)
                int                 max_rounds = 0)         // optional maximum number of rounds
        {
            vector<vector<T>> new_knots;                               // new knots in each dim.
            ErrorStats<T> error_stats;

            // debug
            if (verbose >= 2)
                fmt::print(stderr, "DEBUG: Using OrigAdaptiveEncode() w/ full-d knot splitting\n\n");

            VectorX<T> myextents = extents.size() ? extents : VectorX<T>::Ones(mfa_data.tmesh.tensor_prods[0].ctrl_pts.cols());

            mfa::NewKnots<T> nk(mfa_data, input);

            // loop until no change in knots
            for (int iter = 0; ; iter++)
            {
                // encode tensor product 0
                TensorProduct<T>&t = mfa_data.tmesh.tensor_prods[0];
                for (auto j = 0; j < dom_dim; j++)
                    t.nctrl_pts[j] = mfa_data.tmesh.all_knots[j].size() - mfa_data.p(j) - 1;
                Encode(t.nctrl_pts, t.ctrl_pts, t.weights, weighted);

                if (max_rounds > 0 && iter >= max_rounds)               // optional cap on number of rounds
                {
                    if (verbose >= 2)
                        fmt::print(stderr, "\nDone; max iterations reached.\n\n");
                    break;
                }

                if (verbose >= 2)
                    fmt::print(stderr, "\n--- Iteration %d ---\n", iter);

                // check all knots spans for error
                vector<vector<KnotIdx>>     inserted_knot_idxs(dom_dim);   // indices in each dim. of inserted knots in full knot vector after insertion
                vector<vector<T>>           inserted_knots(dom_dim);       // knots to be inserted in each dim.
                vector<TensorIdx>           parent_tensor_idxs;                     // tensors having knots inserted
                vector<TensorProduct<T>>    new_tensors;                            // empty, unused
                bool done = nk.AllErrorSpans(
                        0,
                        myextents,
                        err_limit,
                        true,
                        new_tensors,
                        parent_tensor_idxs,
                        inserted_knot_idxs,
                        inserted_knots,
                        error_stats);

                // no new knots to be added
                if (done)
                {
                    if (verbose >= 2)
                        fmt::print(stderr, "\nDone; no new knots added.\n\n");
                    break;
                }

                // insert new knots into knot vectors
                int n_insertions = parent_tensor_idxs.size();                       // number of knots to insert
                for (auto j = 0; j < dom_dim; j++)
                    assert(inserted_knot_idxs[j].size() == n_insertions &&
                            inserted_knots[j].size() == n_insertions);

                vector<bool> inserted(dom_dim);                            // whether the current insertion succeed (in each dim)

                for (auto i = 0; i < n_insertions; i++)                             // for all knots to be inserted
                {
                    // insert the new knots into tmesh all_knots
                    for (auto j = 0; j < dom_dim; j++)
                    {
                        inserted[j] = false;
                        if (mfa_data.tmesh.insert_knot(
                                    j,
                                    0,                                              // all knots at level 0 in this version
                                    inserted_knots[j][i],
                                    input.params->param_grid,
                                    inserted_knot_idxs[j][i]))
                        {
                            inserted[j] = true;
                            // increment subsequent insertions
                            for (auto k = 0; k < n_insertions; k++)
                            {
                                if (inserted_knot_idxs[j][k] > inserted_knot_idxs[j][i])
                                    inserted_knot_idxs[j][k]++;
                            }
                        }
                    }   // dimension
                }   // knot insertions

                if (verbose)
                    PrintAdaptiveStats(error_stats);
            }   // iterations
        }

#endif

        // adaptive encoding for overlays
        void OverlaysAdaptiveEncode(
                T                   err_limit,                          // maximum allowable normalized error
                bool                weighted,                           // solve for and use weights
                const VectorX<T>&   extents,                            // extents in each dimension, for normalizing error (size 0 means do not normalize)
                int                 max_rounds = 0)                     // optional maximum number of rounds
        {
            // debug
            fmt::print(stderr, "Called OverlaysAdaptiveEncode\n");

            auto& tmesh         = mfa_data.tmesh;
            auto& tensor_prods  = tmesh.tensor_prods;
            int parent_level = 0;                                       // parent level currently being refined

            // timing
            double t0 = MPI_Wtime();

            TensorProduct<T>&t = tensor_prods[0];                       // fixed encode assumes the tmesh has only one tensor product
            Encode(t.nctrl_pts, t.ctrl_pts, t.weights, weighted);
            t.parent_exists = false;
            tmesh.hash_all_tensors();
            tmesh.hash_all_tensors_dim();

            // timing
            fmt::print(stderr, "\nInitial full encode time:   {:.3e} s.\n", MPI_Wtime() - t0);

            // debug: print tmesh
//             fmt::print(stderr, "\n----- initial T-mesh -----\n\n");
//             tmesh.print();
//             fmt::print(stderr, "--------------------------\n\n");

            vector<TensorProduct<T>>    new_tensors;                    // newly refined tensors to be added

            // intersection proximity (pad) between tensors based on degree (assumes same for all dims)
            VectorXi& p = mfa_data.p;

            // padding for all tensors, found empirically to be best, but only tested p=2 and p=3
            int pad         = p(0) % 2 == 0 ? p(0) : p(0) + 1;

            // extra padding for tensor at global edge
            int edge_pad    = (p(0) / 2) + 2;

            // loop until all tensors are done
            int iter;
            for (iter = 0; ; iter++)
            {
                if (max_rounds > 0 && iter >= max_rounds)               // optional cap on number of rounds
                    break;

                if (verbose)
                    fmt::print(stderr, "\n--- Iteration {}, refining level {} ---\n", iter, parent_level);

                // debug
//                 fmt::print(stderr, "\nTmesh before refinement\n\n");
//                 tmesh.print(true, true, false, false);

#ifdef MFA_EDGE_AVOID_ERROR
                {
                    double t_err = MPI_Wtime();
                    ComputeEdgeErrors(extents);                         // current model error, before Refine inserts knots
#ifdef MFA_DEBUG_ADAPTIVE
                    fmt::print(stderr, "[DEBUG_ADAPTIVE] ComputeEdgeErrors time {:.3e} s\n", MPI_Wtime() - t_err);
#endif
                }
#endif
#ifdef MFA_DEBUG_STAGES
                // errors of current model, before Refine inserts knots (decoding after insertion is very slow)
                vector<T> errs_pre_add, errs_post_add, errs_post_resolve;
                DebugAllErrors(extents, errs_pre_add);
                vector<MatrixX<T>> ctrl_snap;
                vector<vector<vector<KnotIdx>>> knot_idx_snap;
                for (auto& t : tensor_prods)
                {
                    ctrl_snap.push_back(t.ctrl_pts);
                    knot_idx_snap.push_back(t.knot_idxs);
                }
                vector<vector<T>> all_knots_snap = tmesh.all_knots;
                auto report_snap = [&](const char* stage)
                {
                    for (auto k = 0; k < ctrl_snap.size(); k++)
                    {
                        auto& t = tensor_prods[k];
                        bool same_shape = t.ctrl_pts.rows() == ctrl_snap[k].rows();
                        T dmax = same_shape ? (t.ctrl_pts - ctrl_snap[k]).cwiseAbs().maxCoeff() : -1;
                        // knot values of the tensor before and after
                        bool knots_same = true;
                        for (auto j = 0; j < dom_dim; j++)
                        {
                            if (t.knot_idxs[j].size() != knot_idx_snap[k][j].size())
                            {
                                knots_same = false;
                                break;
                            }
                            for (auto i = 0; i < t.knot_idxs[j].size(); i++)
                                if (tmesh.all_knots[j][t.knot_idxs[j][i]] != all_knots_snap[j][knot_idx_snap[k][j][i]])
                                    knots_same = false;
                        }
                        fmt::print(stderr, "[DEBUG_ADAPTIVE]   after {}: tensor {} ctrl pts rows {} -> {} max |dP| {:.3e}; knot values {} (nknots [{}] -> [{}])\n",
                                stage, k, ctrl_snap[k].rows(), t.ctrl_pts.rows(), dmax, knots_same ? "same" : "CHANGED",
                                fmt::join(vector<size_t>{knot_idx_snap[k][0].size(), dom_dim > 1 ? knot_idx_snap[k][1].size() : 0}, ","),
                                fmt::join(vector<size_t>{t.knot_idxs[0].size(), dom_dim > 1 ? t.knot_idxs[1].size() : 0}, ","));
                    }
                };
#endif
#ifdef MFA_DEBUG_STAGES
                // contributions at a probe point (env MFA_PROBE="i,j"), before refinement
                typedef typename Decoder<T>::CtrlPtContrib Contrib;
                vector<Contrib> probe_before;
                T probe_bsum_before = 0.0;
                VectorX<T> probe_param(dom_dim);
                bool probe = getenv("MFA_PROBE") != NULL && dom_dim == 2;
                if (probe)
                {
                    int pi, pj;
                    sscanf(getenv("MFA_PROBE"), "%d,%d", &pi, &pj);
                    probe_param(0) = input.params->param_grid[0][pi];
                    probe_param(1) = input.params->param_grid[1][pj];
                    Decoder<T> dec(mfa_data, 0);
                    dec.VolPt_tmesh_contribs(probe_param, probe_before, probe_bsum_before);
                }
                auto report_probe = [&](const char* stage)
                {
                    if (!probe)
                        return;
                    Decoder<T> dec(mfa_data, 0);
                    vector<Contrib> after;
                    T bsum;
                    dec.VolPt_tmesh_contribs(probe_param, after, bsum);
                    auto val = [&](const vector<Contrib>& c, T bs)
                    {
                        T v = 0.0;
                        for (auto& e : c)
                            v += e.B * tensor_prods[e.t_idx].ctrl_pts(e.row, tensor_prods[e.t_idx].ctrl_pts.cols() - 1);
                        return v / bs;
                    };
                    for (auto k = 0; k < tensor_prods.size(); k++)
                        fmt::print(stderr, "[DEBUG_ADAPTIVE]   probe tensor {} level {} parent {} knot_mins [{}] knot_maxs [{}] params [{:.4f},{:.4f}]-[{:.4f},{:.4f}]\n",
                                k, tensor_prods[k].level, tensor_prods[k].parent,
                                fmt::join(tensor_prods[k].knot_mins, ","), fmt::join(tensor_prods[k].knot_maxs, ","),
                                tmesh.all_knots[0][tensor_prods[k].knot_mins[0]], tmesh.all_knots[1][tensor_prods[k].knot_mins[1]],
                                tmesh.all_knots[0][tensor_prods[k].knot_maxs[0]], tmesh.all_knots[1][tensor_prods[k].knot_maxs[1]]);
                    fmt::print(stderr, "[DEBUG_ADAPTIVE]   probe param [{:.4f},{:.4f}] deepest tensor {}\n",
                            probe_param(0), probe_param(1), tmesh.find_tensor(probe_param));
                    fmt::print(stderr, "[DEBUG_ADAPTIVE]   probe after {}: ncontribs {} -> {} B_sum {:.6e} -> {:.6e} value {:.6e} -> {:.6e}\n",
                            stage, probe_before.size(), after.size(), probe_bsum_before, bsum,
                            val(probe_before, probe_bsum_before), val(after, bsum));
                    // contributions only in before / only in after / changed B
                    for (auto& b : probe_before)
                    {
                        bool found = false;
                        for (auto& a : after)
                            if (a.t_idx == b.t_idx && a.row == b.row)
                            {
                                found = true;
                                if (fabs(a.B - b.B) > 1e-12)
                                    fmt::print(stderr, "[DEBUG_ADAPTIVE]     changed: tensor {} row {} B {:.6e} -> {:.6e}\n", b.t_idx, b.row, b.B, a.B);
                            }
                        if (!found)
                            fmt::print(stderr, "[DEBUG_ADAPTIVE]     dropped: tensor {} row {} B {:.6e}\n", b.t_idx, b.row, b.B);
                    }
                    for (auto& a : after)
                    {
                        bool found = false;
                        for (auto& b : probe_before)
                            if (a.t_idx == b.t_idx && a.row == b.row)
                                found = true;
                        if (!found)
                            fmt::print(stderr, "[DEBUG_ADAPTIVE]     added: tensor {} row {} B {:.6e}\n", a.t_idx, a.row, a.B);
                    }
                };
#endif
                Refine(parent_level, iter + 1, err_limit, extents, pad, edge_pad, new_tensors);
#ifdef MFA_DEBUG_STAGES
                report_snap("Refine");
#endif

                // debug
//                 fmt::print(stderr, "\nTmesh after refinement\n\n");
//                 tmesh.print(true, true, false, false);

                // check if number of control points exceeds input points in any dimension (in the case of a single tensor)
                if (tensor_prods.size() == 1)
                {
                    bool done = false;
                    int k;
                    for (k = 0; k < mfa_data.dom_dim; k++)
                    {
                        if (input.ndom_pts(k) <= tensor_prods[0].nctrl_pts(k))
                        {
                            done = true;
                            break;
                        }
                    }
                    if (done)
                    {
                        if (verbose)
                            fmt::print(stderr, "\nKnot insertion done after {} iterations; Control points in dim. {} is {} which is the max.\n\n",
                                    iter + 1, k, tensor_prods[0].nctrl_pts(k));
                        break;
                    }
                }
                // check if all levels are done
                if (parent_level >= tmesh.max_level)
                {
                    if (verbose)
                        fmt::print(stderr, "\nKnot insertion done after {} iterations; no new knots added.\n\n", iter + 1);
                    break;
                }
                else                                                // one iteration only is done
                {
#ifdef MFA_EDGE_AVOID_GRADIENT
                    AdjustEdgesAvoidSteep(new_tensors, extents, err_limit, pad, edge_pad);
#endif
#ifdef MFA_EDGE_AVOID_ERROR
                    AdjustEdgesAvoidError(new_tensors, err_limit, pad, edge_pad);
#endif
                    CheckNewTensors(new_tensors, pad, edge_pad);
                    double add_tensors_time = MPI_Wtime();
                    size_t ntensors_before  = tensor_prods.size();
#ifdef MFA_RESOLVE_PARENT_BAND
                    size_t first_new = tensor_prods.size();
#endif
                    bool add_success = AddNewTensors(new_tensors);
                    add_tensors_time = MPI_Wtime() - add_tensors_time;
                    // candidates include those later merged into others or removed (marked with level < 0)
                    fmt::print(stderr, "Level {} done, {} candidate tensor(s), {} new tensor(s) added\n",
                            parent_level, new_tensors.size(), tensor_prods.size() - ntensors_before);
//                     fmt::print(stderr, "Solving and adding new tensors time:   {:.3e} s.\n", add_tensors_time);
#ifdef MFA_DEBUG_STAGES
                    report_snap("AddNewTensors");
                    report_probe("AddNewTensors");
                    DebugAllErrors(extents, errs_post_add);
                    DebugStageDiff("AddNewTensors", errs_pre_add, errs_post_add, err_limit);
                    if (getenv("MFA_PROBE"))
                    {
                        int pi, pj;
                        sscanf(getenv("MFA_PROBE"), "%d,%d", &pi, &pj);
                        size_t pidx = pi + (size_t)pj * input.ndom_pts(0);
                        fmt::print(stderr, "[DEBUG_ADAPTIVE]   probe norm err {:.4e} -> {:.4e}\n", errs_pre_add[pidx], errs_post_add[pidx]);
                    }
#endif
#ifdef MFA_RESOLVE_PARENT_BAND
                    if (add_success && tensor_prods.size() > first_new)
                        ResolveParentBands(first_new, extents, err_limit);
#ifdef MFA_DEBUG_STAGES
                    DebugAllErrors(extents, errs_post_resolve);
                    DebugStageDiff("ResolveParentBands", errs_post_add, errs_post_resolve, err_limit);
#endif
#endif
                    if (add_success)
                        parent_level++;
                    new_tensors.clear();
#ifdef MFA_DEBUG_ADAPTIVE
                    DebugGlobalError(extents, err_limit);
#endif
                }
            }   // iterations

            fmt::print(stderr, "{} iterations.\n", iter + 1);
            fmt::print(stderr, "{} tensor products.\n", tensor_prods.size());

            // debug: print tmesh
            fmt::print(stderr, "\n----- final T-mesh -----\n\n");
            tmesh.print(false, false, false, false);
            fmt::print(stderr, "--------------------------\n\n");

            // debug: check all spans
            // TODO: comment out after code is debugged
            mfa::NewKnots<T> nk(mfa_data, input);
            if (!nk.CheckAllSpans())
                throw MFAError(fmt::format("AdaptiveEncode(): Error: failed checking all spans for input points\n"));

            // debug: check if all tensors are marked done
            // TODO: comment out after code is debugged
            bool all_done = true;
            for (auto i = 0; i < tensor_prods.size(); i++)
            {
                bool first = true;
                auto& t = tensor_prods[i];
                if (!t.done)
                {
                    if (first)
                        fmt::print(stderr,"\n");
                    fmt::print(stderr, "Tensor {} level {} is not marked done.\n", i, t.level);
                    fmt::print(stderr, "This is normal if the number of rounds is capped; otherwise this should not happen.\n");
                    all_done    = false;
                    first       = false;
                }
            }
            if (all_done)
                fmt::print(stderr, "All tensors are marked as done.\n");

            // debug: confirm that all tensors will have at least p control points
            // TODO: comment out once the code is debugged
            for (auto i = 0; i < tensor_prods.size(); i++)
            {
                if (!tmesh.check_num_ctrl_degree(i, 0))
                {
                    auto& t = tensor_prods[i];
                    fmt::print(stderr, "Error: Refine(): tensor {} has fewer than p control points. This should not happen\n", i);
                    fmt::print(stderr, "knot_mins [{}] knot_maxs[{}] level {}\n",
                            fmt::join(t.knot_mins, ","), fmt::join(t.knot_maxs, ","), t.level);
                    fmt::print(stderr, "\nAddNewTensors(): T-mesh:\n");
                    tmesh.print(true, true, false, false);
                    abort();
                }
            }

            // debug: verify that the local knots stored in all tensors correspond to the global knots
            // TODO: comment out after code is debugged
            if (!tmesh.check_local_knots())
                throw MFAError(fmt::format("AdaptiveEncode(): Error: failed checking local knots of tensors\n"));
        }

        // adaptive encoding for T-mesh
        void TmeshAdaptiveEncode(
                T                   err_limit,                          // maximum allowable normalized error
                bool                weighted,                           // solve for and use weights
                const VectorX<T>&   extents,                            // extents in each dimension, for normalizing error (size 0 means do not normalize)
                int                 max_rounds = 0)                     // optional maximum number of rounds
        {
            // debug
            fmt::print(stderr, "Called TmeshAdaptiveEncode\n");

            auto& tmesh         = mfa_data.tmesh;
            auto& tensor_prods  = tmesh.tensor_prods;
            int parent_level = 0;                                       // parent level currently being refined

            // timing
            double t0 = MPI_Wtime();

            TensorProduct<T>&t = tensor_prods[0];                       // fixed encode assumes the tmesh has only one tensor product
            Encode(t.nctrl_pts, t.ctrl_pts, t.weights, weighted);
            t.parent_exists = false;

            // timing
            fmt::print(stderr, "\nInitial full encode time:   {:.3e} s.\n", MPI_Wtime() - t0);

            // debug: print tmesh
//             fmt::print(stderr, "\n----- initial T-mesh -----\n\n");
//             tmesh.print();
//             fmt::print(stderr, "--------------------------\n\n");

            vector<TensorProduct<T>>    new_tensors;                    // newly refined tensors to be added

            // intersection proximity between tensors (assumes same for all dims)
            VectorXi& p = mfa_data.p;

            // padding for all tensors
            // following was found empirically to be best: even p: pad = p + 1; odd p: pad = p + 2
            // only tested p=2 and p=3, however
            int pad         = p(0) % 2 == 0 ? p(0) + 1 : p(0) + 2;
//             int pad         = p(0) % 2 == 0 ? p(0) + 0 : p(0) + 1;

            // tightest pad possible, leaving only p control points in a tensor
            int tightest_pad = (p(0) % 2 == 0 ? p(0) : p(0) - 1);

            // extra padding for tensor at global edge
            int edge_pad    = (p(0) / 2) + 2;

            // loop until all tensors are done
            int iter;
            for (iter = 0; ; iter++)
            {
                if (max_rounds > 0 && iter >= max_rounds)               // optional cap on number of rounds
                    break;

                if (verbose)
                    fmt::print(stderr, "\n--- Iteration {}, refining level {} ---\n", iter, parent_level);

                // debug
//                 fmt::print(stderr, "\nTmesh before refinement\n\n");
//                 tmesh.print(true, true, false, false);

                Refine(parent_level, iter + 1, err_limit, extents, pad, edge_pad, new_tensors);

                int nupdated = UpdateExistingTensors(new_tensors);  // candidates matching existing tensors, refined in place

                // check if number of control points exceeds input points in any dimension (in the case of a single tensor)
                if (tensor_prods.size() == 1)
                {
                    bool done = false;
                    int k;
                    for (k = 0; k < mfa_data.dom_dim; k++)
                    {
                        if (input.ndom_pts(k) <= tensor_prods[0].nctrl_pts(k))
                        {
                            done = true;
                            break;
                        }
                    }
                    if (done)
                    {
                        if (verbose)
                            fmt::print(stderr, "\nKnot insertion done after {} iterations; Control points in dim. {} is {} which is the max.\n\n",
                                    iter + 1, k, tensor_prods[0].nctrl_pts(k));
                        break;
                    }
                }
                // check if all levels are done
                if (parent_level >= tmesh.max_level)
                {
                    if (verbose)
                        fmt::print(stderr, "\nKnot insertion done after {} iterations; no new knots added.\n\n", iter + 1);
                    break;
                }
                else                                                // one iteration only is done
                {
                    CheckNewTensors(new_tensors, pad, edge_pad);
                    double add_tensors_time = MPI_Wtime();
                    size_t ntensors_before  = tensor_prods.size();
                    bool add_success = AddNewTensors(new_tensors, tightest_pad);
                    add_tensors_time = MPI_Wtime() - add_tensors_time;
                    // candidates include those later merged into others, removed, or matching existing tensors (marked with level < 0)
                    if (nupdated)
                        fmt::print(stderr, "Level {} done, {} candidate tensor(s), {} existing tensor(s) updated, {} new tensor(s) added\n",
                                parent_level, new_tensors.size(), nupdated, tensor_prods.size() - ntensors_before);
                    else
                        fmt::print(stderr, "Level {} done, {} candidate tensor(s), {} new tensor(s) added\n",
                                parent_level, new_tensors.size(), tensor_prods.size() - ntensors_before);
                    fmt::print(stderr, "Solving and adding new tensors time:   {:.3e} s.\n", add_tensors_time);
                    if (add_success)
                        parent_level++;
                    new_tensors.clear();
                }
            }   // iterations

            fmt::print(stderr, "{} iterations.\n", iter + 1);
            fmt::print(stderr, "{} tensor products.\n", tensor_prods.size());

            // debug: print tmesh
            fmt::print(stderr, "\n----- final T-mesh -----\n\n");
            tmesh.print(true, true, false, false);
            fmt::print(stderr, "--------------------------\n\n");

            // debug: check all spans
            // TODO: comment out after code is debugged
            mfa::NewKnots<T> nk(mfa_data, input);
            if (!nk.CheckAllSpans())
                throw MFAError(fmt::format("AdaptiveEncode(): Error: failed checking all spans for input points\n"));

            // debug: check if all tensors are marked done
            // TODO: comment out after code is debugged
            bool all_done = true;
            for (auto i = 0; i < tensor_prods.size(); i++)
            {
                bool first = true;
                auto& t = tensor_prods[i];
                if (!t.done)
                {
                    if (first)
                        fmt::print(stderr,"\n");
                    fmt::print(stderr, "Tensor {} level {} is not marked done.\n", i, t.level);
                    fmt::print(stderr, "This is normal if the number of rounds is capped; otherwise this should not happen.\n");
                    all_done    = false;
                    first       = false;
                }
            }
            if (all_done)
                fmt::print(stderr, "All tensors are marked as done.\n");

            // debug: confirm that all tensors will have at least p control points
            // TODO: comment out once the code is debugged
            for (auto i = 0; i < tensor_prods.size(); i++)
            {
                if (!tmesh.check_num_ctrl_degree(i, 0))
                {
                    auto& t = tensor_prods[i];
                    fmt::print(stderr, "Error: Refine(): tensor {} has fewer than p control points. This should not happen\n", i);
                    fmt::print(stderr, "knot_mins [{}] knot_maxs[{}] level {}\n",
                            fmt::join(t.knot_mins, ","), fmt::join(t.knot_maxs, ","), t.level);
                    fmt::print(stderr, "\nAddNewTensors(): T-mesh:\n");
                    tmesh.print(true, true, false, false);
                    abort();
                }
            }

            // debug: verify that the local knots stored in all tensors correspond to the global knots
            // TODO: comment out after code is debugged
            if (!tmesh.check_local_knots())
                throw MFAError(fmt::format("AdaptiveEncode(): Error: failed checking local knots of tensors\n"));

            // debug: print tmesh
//             fmt::print(stderr, "\n----- final T-mesh -----\n\n");
//             tmesh.print(false, true, false, false);
//             fmt::print(stderr, "--------------------------\n\n");
        }

    private:

#ifdef MFA_RESOLVE_PARENT_BAND

#ifndef MFA_RESOLVE_BAND_WIDTH
#define MFA_RESOLVE_BAND_WIDTH  -1      // parent band width in parent knots; -1: p
#endif
#ifndef MFA_RESOLVE_CHILD_BAND
#define MFA_RESOLVE_CHILD_BAND  -1      // child band width in child knots; -1: p, 0: no child control points
#endif
#ifndef MFA_RESOLVE_LAMBDA
#define MFA_RESOLVE_LAMBDA      1e-6    // Tikhonov lambda relative to mean diagonal of N^T N
#endif

        // decodes a point using only the control points of one tensor and the knots of that tensor (its own level)
        // used for diagnosing how well the parent alone represents its level
        // per-dimension precomputed local knot vectors (in parameter space) of the control points of the tensor
        struct AloneBasis
        {
            vector<vector<vector<T>>>   loc_knots;      // [dim][ctrl pt idx][p + 2]
            vector<vector<bool>>        valid;          // [dim][ctrl pt idx] local knot vector fully inside the tensor
        };

        void InitAloneBasis(
                const TensorProduct<T>& t,
                AloneBasis&             ab) const
        {
            const auto& tmesh = mfa_data.tmesh;
            ab.loc_knots.resize(dom_dim);
            ab.valid.resize(dom_dim);
            for (auto i = 0; i < dom_dim; i++)
            {
                int p           = mfa_data.p(i);
                int nknots      = p + 2;
                int nprev       = p % 2 == 0 ? nknots / 2 - 1 : nknots / 2;
                const auto& kidx = t.knot_idxs[i];
                int last        = tmesh.all_knots[i].size() - 1;
                ab.loc_knots[i].resize(t.nctrl_pts(i));
                ab.valid[i].resize(t.nctrl_pts(i));
                for (auto j = 0; j < t.nctrl_pts(i); j++)
                {
                    KnotIdx a   = tmesh.ctrl_pt_anchor_dim(i, t, j);
                    int pos     = std::lower_bound(kidx.begin(), kidx.end(), a) - kidx.begin();
                    bool valid  = true;
                    ab.loc_knots[i][j].resize(nknots);
                    for (auto n = 0; n < nknots; n++)
                    {
                        int q = pos - nprev + n;
                        KnotIdx g;
                        if (q < 0)
                        {
                            g = t.knot_mins[i] == 0 ? 0 : kidx.front();
                            if (t.knot_mins[i] != 0)
                                valid = false;
                        }
                        else if (q >= (int)kidx.size())
                        {
                            g = t.knot_maxs[i] == last ? last : kidx.back();
                            if (t.knot_maxs[i] != last)
                                valid = false;
                        }
                        else
                            g = kidx[q];
                        ab.loc_knots[i][j][n] = tmesh.all_knots[i][g];
                    }
                    ab.valid[i][j] = valid;
                }
            }
        }

        // returns false if the point cannot be decoded with the tensor alone (some basis function crosses the tensor boundary)
        bool DecodeAlone(
                const TensorProduct<T>& t,
                const AloneBasis&       ab,
                const MatrixX<T>&       ctrl_pts,       // control points of t to use
                const VectorX<T>&       param,
                VectorX<T>&             out_pt) const
        {
            vector<vector<pair<int, T>>> nz(dom_dim);
            for (auto i = 0; i < dom_dim; i++)
            {
                T u = param(i);
                for (auto j = 0; j < t.nctrl_pts(i); j++)
                {
                    const auto& lk = ab.loc_knots[i][j];
                    if (u < lk.front() || u > lk.back())
                        continue;
                    if (!ab.valid[i][j])
                        return false;
                    T B = mfa_data.OneBasisFun(i, u, lk);
                    if (B != 0.0)
                        nz[i].push_back(make_pair(j, B));
                }
                if (nz[i].empty())
                    return false;
            }
            VectorXi n(dom_dim);
            for (auto i = 0; i < dom_dim; i++)
                n(i) = nz[i].size();
            VolIterator it(n);
            VolIterator cp_it(t.nctrl_pts);
            VectorXi    ijk(dom_dim), cp_ijk(dom_dim);
            out_pt = VectorX<T>::Zero(ctrl_pts.cols());
            T B_sum = 0.0;
            while (!it.done())
            {
                it.idx_ijk(it.cur_iter(), ijk);
                T B = 1.0;
                for (auto i = 0; i < dom_dim; i++)
                {
                    cp_ijk(i) = nz[i][ijk(i)].first;
                    B *= nz[i][ijk(i)].second;
                }
                out_pt += B * ctrl_pts.row(cp_it.ijk_idx(cp_ijk)).transpose();
                B_sum += B;
                it.incr_iter();
            }
            if (B_sum <= 0.0)
                return false;
            out_pt /= B_sum;
            return true;
        }

        // after the children of a level are added, jointly re-solve (all dims at once, not separably) a band of
        // immediate-parent control points just outside each child edge and child control points just inside each
        // interior child edge, fitting the composite decoded model to the input points
        // solves (N^T N + lambda I) dP = N^T (Q - C), P += dP
        // N(i, j) = B_j(u_i) / B_sum(u_i) (same normalized basis as the decoder)
        void ResolveParentBands(
                size_t              first_new,          // index of first tensor added in this level
                const VectorX<T>&   extents,            // extents for normalizing errors (size 0: do not normalize)
                T                   err_limit)          // normalized error limit (for diagnostics)
        {
            auto&       tmesh       = mfa_data.tmesh;
            auto&       tensor_prods = tmesh.tensor_prods;
            int         pdim        = mfa_data.max_dim - mfa_data.min_dim + 1;
            VectorX<T>  ext         = extents.size() ? extents : VectorX<T>::Ones(input.pt_dim);
            VectorXi    all_npts    = input.ndom_pts();
            VolIterator dom_iter(all_npts);
            size_t      npts        = dom_iter.tot_iters();
            Decoder<T>  decoder(mfa_data, 0);
            typedef typename Decoder<T>::CtrlPtContrib Contrib;

            double t_start = MPI_Wtime();

            // group new tensors by parent
            std::map<TensorIdx, vector<TensorIdx>> children_of;
            for (auto k = first_new; k < tensor_prods.size(); k++)
                if (tensor_prods[k].parent_exists)
                    children_of[tensor_prods[k].parent].push_back(k);

            vector<char> marked(npts, 0);
            size_t tot_free_par = 0, tot_free_child = 0, tot_fit = 0;
#ifdef MFA_DEBUG_ADAPTIVE
            static bool consistency_checked = false;
#endif

            for (auto& pc : children_of)
            {
                TensorIdx               par_idx     = pc.first;
                const vector<TensorIdx>& kids       = pc.second;
                TensorProduct<T>&       par         = tensor_prods[par_idx];

                // ----- free control points -----

                // free control points as (tensor, row) pairs; column index = position in the vector
                vector<pair<TensorIdx, size_t>> free_cps;
                vector<vector<KnotIdx>>         free_anchors;
                // per-tensor row -> column lookup (-1: not free)
                vector<pair<TensorIdx, vector<int>>> col_of;

                // parent band
                {
                    vector<vector<KnotIdx>> pad_mins(kids.size(), vector<KnotIdx>(dom_dim));
                    vector<vector<KnotIdx>> pad_maxs(kids.size(), vector<KnotIdx>(dom_dim));
                    for (auto c = 0; c < kids.size(); c++)
                    {
                        const auto& tc = tensor_prods[kids[c]];
                        for (auto i = 0; i < dom_dim; i++)
                        {
                            int w = MFA_RESOLVE_BAND_WIDTH < 0 ? mfa_data.p(i) : MFA_RESOLVE_BAND_WIDTH;
                            tmesh.knot_idx_ofst(par, tc.knot_mins[i], -w, i, true, pad_mins[c][i]);
                            tmesh.knot_idx_ofst(par, tc.knot_maxs[i], w, i, true, pad_maxs[c][i]);
                        }
                    }
                    col_of.push_back(make_pair(par_idx, vector<int>(par.ctrl_pts.rows(), -1)));
                    auto& cols = col_of.back().second;
                    VolIterator vi(par.nctrl_pts);
                    VectorXi ijk(dom_dim);
                    vector<KnotIdx> anchor(dom_dim);
                    vector<TensorIdx> lookup;
                    while (!vi.done())
                    {
                        vi.idx_ijk(vi.cur_iter(), ijk);
                        tmesh.ctrl_pt_anchor(par, ijk, anchor);
                        bool in_band = false, in_kid = false;
                        for (auto c = 0; c < kids.size(); c++)
                        {
                            const auto& tc = tensor_prods[kids[c]];
                            if (tmesh.in(anchor, tc.knot_mins, tc.knot_maxs))
                            {
                                in_kid = true;
                                break;
                            }
                            if (tmesh.in(anchor, pad_mins[c], pad_maxs[c]))
                                in_band = true;
                        }
                        if (in_band && !in_kid && tmesh.lookup_tensor(anchor, lookup) && lookup.back() == par_idx)
                        {
                            cols[vi.cur_iter()] = free_cps.size();
                            free_cps.push_back(make_pair(par_idx, (size_t)vi.cur_iter()));
                            free_anchors.push_back(anchor);
                        }
                        vi.incr_iter();
                    }
                }
                size_t nfree_par = free_cps.size();

                // child bands
                for (auto c = 0; c < kids.size(); c++)
                {
                    TensorIdx   kid_idx = kids[c];
                    const auto& tc      = tensor_prods[kid_idx];
                    col_of.push_back(make_pair(kid_idx, vector<int>(tc.ctrl_pts.rows(), -1)));
                    auto& cols = col_of.back().second;
                    VolIterator vi(tc.nctrl_pts);
                    VectorXi ijk(dom_dim);
                    vector<KnotIdx> anchor(dom_dim);
                    vector<TensorIdx> lookup;
                    while (!vi.done())
                    {
                        vi.idx_ijk(vi.cur_iter(), ijk);
                        tmesh.ctrl_pt_anchor(tc, ijk, anchor);
                        bool in_band = false;
                        for (auto i = 0; i < dom_dim && !in_band; i++)
                        {
                            int p   = mfa_data.p(i);
                            int wc  = MFA_RESOLVE_CHILD_BAND < 0 ? p : MFA_RESOLVE_CHILD_BAND;
                            if (wc == 0)
                                break;
                            if (tc.knot_mins[i] > 0 &&
                                    tmesh.knot_idx_dist(tc, tc.knot_mins[i], anchor[i], i, false) < wc)
                                in_band = true;
                            if (tc.knot_maxs[i] < tmesh.all_knots[i].size() - 1)
                            {
                                KnotIdx d = tmesh.knot_idx_dist(tc, anchor[i], tc.knot_maxs[i], i, false);
                                if ((p % 2 == 1 && d < wc) || (p % 2 == 0 && d <= wc))
                                    in_band = true;
                            }
                        }
                        if (in_band && tmesh.lookup_tensor(anchor, lookup) && lookup.back() == kid_idx)
                        {
                            cols[vi.cur_iter()] = free_cps.size();
                            free_cps.push_back(make_pair(kid_idx, (size_t)vi.cur_iter()));
                            free_anchors.push_back(anchor);
                        }
                        vi.incr_iter();
                    }
                }
                size_t nfree = free_cps.size();
                if (nfree == 0)
                    continue;

                // ----- fit points: union of supports of free control points -----

                vector<size_t> fit_pts;
                {
                    vector<vector<KnotIdx>> loc;
                    VectorXi sub_starts(dom_dim), sub_npts(dom_dim);
                    for (auto f = 0; f < nfree; f++)
                    {
                        tmesh.knot_intersections(free_anchors[f], loc);
                        for (auto i = 0; i < dom_dim; i++)
                        {
                            KnotIdx lo  = loc[i].front();
                            KnotIdx hi  = loc[i].back();
                            size_t  s   = tmesh.all_knot_param_idxs[i][lo];
                            size_t  e   = (hi >= tmesh.all_knots[i].size() - 1) ?
                                all_npts(i) - 1 : tmesh.all_knot_param_idxs[i][hi];
                            if (e > all_npts(i) - 1)
                                e = all_npts(i) - 1;
                            if (e < s)
                                e = s;
                            sub_starts(i)   = s;
                            sub_npts(i)     = e - s + 1;
                        }
                        VolIterator vi(sub_npts, sub_starts, all_npts);
                        while (!vi.done())
                        {
                            size_t idx = vi.sub_full_idx(vi.cur_iter());
                            if (!marked[idx])
                            {
                                marked[idx] = 1;
                                fit_pts.push_back(idx);
                            }
                            vi.incr_iter();
                        }
                    }
                    for (auto idx : fit_pts)
                        marked[idx] = 0;
                    std::sort(fit_pts.begin(), fit_pts.end());
                }
                size_t nfit = fit_pts.size();

                // ----- rows of N and residuals -----

                vector<vector<pair<int, T>>>    rows(nfit);
                MatrixX<T>                      R(nfit, pdim);
                vector<char>                    in_par(nfit, 0);    // fit point is decoded with the parent as the deepest tensor

                auto fill_row = [&](size_t r, VectorXi& ijk, VectorX<T>& param, vector<Contrib>& contribs, VectorX<T>& C)
                {
                    size_t idx = fit_pts[r];
                    dom_iter.idx_ijk(idx, ijk);
                    for (auto j = 0; j < dom_dim; j++)
                        param(j) = input.params->param_grid[j][ijk(j)];
                    T B_sum;
                    decoder.VolPt_tmesh_contribs(param, contribs, B_sum);
                    C.setZero();
                    rows[r].clear();
                    if (B_sum <= 0.0)
                    {
                        R.row(r).setZero();
                        return;
                    }
                    for (auto& ct : contribs)
                    {
                        const auto& tt = tensor_prods[ct.t_idx];
                        C += (ct.B / B_sum) * tt.ctrl_pts.row(ct.row).transpose();
                        for (auto& co : col_of)
                        {
                            if (co.first == ct.t_idx)
                            {
                                int col = co.second[ct.row];
                                if (col >= 0)
                                    rows[r].push_back(make_pair(col, ct.B / B_sum));
                                break;
                            }
                        }
                    }
                    for (auto j = 0; j < pdim; j++)
                        R(r, j) = input.domain(idx, mfa_data.min_dim + j) - C(j);
                    in_par[r] = (tmesh.find_tensor(param) == par_idx);
                };

#ifdef MFA_TBB
                parallel_for (blocked_range<size_t>(0, nfit), [&] (blocked_range<size_t>& br)
                {
                    VectorXi ijk(dom_dim);
                    VectorX<T> param(dom_dim), C(pdim);
                    vector<Contrib> contribs;
                    for (auto r = br.begin(); r < br.end(); r++)
                        fill_row(r, ijk, param, contribs, C);
                });
#else
                {
                    VectorXi ijk(dom_dim);
                    VectorX<T> param(dom_dim), C(pdim);
                    vector<Contrib> contribs;
                    for (auto r = 0; r < nfit; r++)
                        fill_row(r, ijk, param, contribs, C);
                }
#endif

#ifdef MFA_DEBUG_ADAPTIVE
                // one-time check that the contributions reproduce VolPt_tmesh
                if (!consistency_checked)
                {
                    consistency_checked = true;
                    T maxdiff = 0.0;
                    VectorXi ijk(dom_dim);
                    VectorX<T> param(dom_dim), cpt(pdim);
                    size_t nchk = std::min(nfit, (size_t)2000);
                    for (auto r = 0; r < nchk; r++)
                    {
                        size_t idx = fit_pts[r * nfit / nchk];
                        size_t rr  = r * nfit / nchk;
                        dom_iter.idx_ijk(idx, ijk);
                        for (auto j = 0; j < dom_dim; j++)
                            param(j) = input.params->param_grid[j][ijk(j)];
                        decoder.VolPt_tmesh(param, cpt);
                        for (auto j = 0; j < pdim; j++)
                        {
                            T C = input.domain(idx, mfa_data.min_dim + j) - R(rr, j);
                            maxdiff = std::max(maxdiff, fabs(C - cpt(j)) / ext(mfa_data.min_dim + j));
                        }
                    }
                    fmt::print(stderr, "[DEBUG_ADAPTIVE] ResolveParentBands: contribs vs VolPt_tmesh max normalized diff {:.3e} ({} pts)\n",
                            maxdiff, nchk);
                }
#endif

                // ----- assemble and solve -----

                vector<Eigen::Triplet<T>> trips;
                for (auto r = 0; r < nfit; r++)
                    for (auto& e : rows[r])
                        trips.push_back(Eigen::Triplet<T>(r, e.first, e.second));
                SparseMatrixX<T> N(nfit, nfree);
                N.setFromTriplets(trips.begin(), trips.end());
                SparseMatrixX<T> NtN = N.transpose() * N;
                MatrixX<T>       rhs = N.transpose() * R;

                T diag_mean = 0.0;
                VectorX<T> diag0(nfree);                                // diagonal of N^T N before regularization
                for (auto j = 0; j < nfree; j++)
                {
                    diag0(j) = NtN.coeff(j, j);
                    diag_mean += diag0(j);
                }
                diag_mean /= nfree;
                T lambda = MFA_RESOLVE_LAMBDA * (diag_mean > 0.0 ? diag_mean : 1.0);
                SparseMatrixX<T> I(nfree, nfree);
                I.setIdentity();
                NtN += lambda * I;

                Eigen::SimplicialLDLT<SparseMatrixX<T>> solver;
                solver.compute(NtN);
                if (solver.info() != Eigen::Success)
                {
                    fmt::print(stderr, "WARNING: ResolveParentBands: factorization failed for parent {}, skipping\n", par_idx);
                    continue;
                }
                MatrixX<T> dP = solver.solve(rhs);
                if (solver.info() != Eigen::Success)
                {
                    fmt::print(stderr, "WARNING: ResolveParentBands: solve failed for parent {}, skipping\n", par_idx);
                    continue;
                }

#ifdef MFA_DEBUG_ADAPTIVE
                MatrixX<T> par_old_ctrl = par.ctrl_pts;
#endif

                // update control points
                for (auto f = 0; f < nfree; f++)
                    tensor_prods[free_cps[f].first].ctrl_pts.row(free_cps[f].second) += dP.row(f);

                tot_free_par    += nfree_par;
                tot_free_child  += nfree - nfree_par;
                tot_fit         += nfit;

#ifdef MFA_DEBUG_ADAPTIVE
                {
                    // composite error before / after (decode is linear in the control points: r_after = r - N dP)
                    MatrixX<T> R_after = R - N * dP;
                    auto nerr = [&](const MatrixX<T>& M, size_t r)
                    {
                        T e = 0.0;
                        for (auto j = 0; j < pdim; j++)
                            e = std::max(e, fabs(M(r, j)) / ext(mfa_data.min_dim + j));
                        return e;
                    };
                    T max_b = 0, max_a = 0, ss_b = 0, ss_a = 0, max_incr = 0;
                    size_t nbad_b = 0, nbad_a = 0, nnew_bad = 0;
                    for (auto r = 0; r < nfit; r++)
                    {
                        T eb = nerr(R, r), ea = nerr(R_after, r);
                        max_b = std::max(max_b, eb);
                        max_a = std::max(max_a, ea);
                        ss_b += eb * eb;
                        ss_a += ea * ea;
                        max_incr = std::max(max_incr, ea - eb);
                        if (eb > err_limit) nbad_b++;
                        if (ea > err_limit) nbad_a++;
                        if (eb <= err_limit && ea > err_limit) nnew_bad++;
                    }

                    // parent alone before / after on band points decoded with the parent as the deepest tensor
                    AloneBasis ab;
                    InitAloneBasis(par, ab);
                    T pa_max_b = 0, pa_max_a = 0;
                    size_t npa = 0, npa_skip = 0;
                    VectorXi ijk(dom_dim);
                    VectorX<T> param(dom_dim), cb(pdim), ca(pdim);
                    for (auto r = 0; r < nfit; r++)
                    {
                        if (!in_par[r] || rows[r].empty())
                            continue;
                        size_t idx = fit_pts[r];
                        dom_iter.idx_ijk(idx, ijk);
                        for (auto j = 0; j < dom_dim; j++)
                            param(j) = input.params->param_grid[j][ijk(j)];
                        if (!DecodeAlone(par, ab, par_old_ctrl, param, cb) || !DecodeAlone(par, ab, par.ctrl_pts, param, ca))
                        {
                            npa_skip++;
                            continue;
                        }
                        npa++;
                        for (auto j = 0; j < pdim; j++)
                        {
                            T q = input.domain(idx, mfa_data.min_dim + j);
                            pa_max_b = std::max(pa_max_b, fabs(cb(j) - q) / ext(mfa_data.min_dim + j));
                            pa_max_a = std::max(pa_max_a, fabs(ca(j) - q) / ext(mfa_data.min_dim + j));
                        }
                    }

                    T max_dp = 0.0;
                    for (auto f = 0; f < nfree; f++)
                        for (auto j = 0; j < pdim; j++)
                            max_dp = std::max(max_dp, fabs(dP(f, j)) / ext(mfa_data.min_dim + j));

                    fmt::print(stderr, "[DEBUG_ADAPTIVE] ResolveParentBands: parent {} (level {}) {} children: free cps parent {} child {}, fit pts {}, lambda {:.3e}\n",
                            par_idx, par.level, kids.size(), nfree_par, nfree - nfree_par, nfit, lambda);
                    fmt::print(stderr, "[DEBUG_ADAPTIVE]     composite err at fit pts: max {:.3e} -> {:.3e}, rms {:.3e} -> {:.3e}, bad {} -> {} (newly bad {}, max incr {:.3e}), max |dP| {:.3e}\n",
                            max_b, max_a, sqrt(ss_b / nfit), sqrt(ss_a / nfit), nbad_b, nbad_a, nnew_bad, max_incr, max_dp);
                    fmt::print(stderr, "[DEBUG_ADAPTIVE]     parent-alone err at band pts: max {:.3e} -> {:.3e} ({} pts, {} skipped at parent boundary)\n",
                            pa_max_b, pa_max_a, npa, npa_skip);

                    // ----- thin band diagnostics -----

                    // per-column: normalized |dP|, coupling (diag of N^T N relative to mean), nnz (fit pts touched), max entry
                    VectorX<T>  dp_col(nfree);
                    vector<int> nnz_col(nfree);
                    VectorX<T>  maxN_col(nfree);
                    for (auto f = 0; f < nfree; f++)
                    {
                        T m = 0.0;
                        for (auto j = 0; j < pdim; j++)
                            m = std::max(m, fabs(dP(f, j)) / ext(mfa_data.min_dim + j));
                        dp_col(f)   = m;
                        nnz_col[f]  = 0;
                        maxN_col(f) = 0.0;
                        for (typename SparseMatrixX<T>::InnerIterator it(N, f); it; ++it)
                        {
                            nnz_col[f]++;
                            maxN_col(f) = std::max(maxN_col(f), fabs(it.value()));
                        }
                    }

                    // (i) weak coupling: distribution of relative diagonal
                    size_t nweak3 = 0, nweak2 = 0, nweak1 = 0;
                    T min_rel = std::numeric_limits<T>::max();
                    for (auto f = 0; f < nfree; f++)
                    {
                        T rel = diag0(f) / diag_mean;
                        min_rel = std::min(min_rel, rel);
                        if (rel < 1e-3) nweak3++;
                        if (rel < 1e-2) nweak2++;
                        if (rel < 1e-1) nweak1++;
                    }

                    // worst control points by |dP|
                    vector<int> order(nfree);
                    for (auto f = 0; f < nfree; f++)
                        order[f] = f;
                    std::sort(order.begin(), order.end(), [&](int a, int b) { return dp_col(a) > dp_col(b); });

                    // max |dP| among well-coupled columns (rel diag >= 0.1): large values indicate cancellation (ii)
                    T max_dp_strong = 0.0, max_dp_weak = 0.0;
                    for (auto f = 0; f < nfree; f++)
                    {
                        if (diag0(f) / diag_mean >= 0.1)
                            max_dp_strong = std::max(max_dp_strong, dp_col(f));
                        else
                            max_dp_weak = std::max(max_dp_weak, dp_col(f));
                    }

                    // (ii) conditioning estimate from LDLT diagonal
                    VectorX<T> D = solver.vectorD();
                    T dmax = D.cwiseAbs().maxCoeff();
                    T dmin = D.cwiseAbs().minCoeff();

                    // (iii) newly bad points: are they touched by large-|dP| control points?
                    T max_dp_newbad = 0.0;
                    for (auto r = 0; r < nfit; r++)
                    {
                        T eb = nerr(R, r), ea = nerr(R_after, r);
                        if (eb <= err_limit && ea > err_limit)
                            for (auto& e : rows[r])
                                max_dp_newbad = std::max(max_dp_newbad, dp_col(e.first));
                    }

                    fmt::print(stderr, "[DEBUG_ADAPTIVE]     coupling: min rel diag {:.3e}, cols rel diag < 1e-3: {} < 1e-2: {} < 1e-1: {} (of {}); LDLT |D| max/min {:.3e}\n",
                            min_rel, nweak3, nweak2, nweak1, nfree, dmax / dmin);
                    fmt::print(stderr, "[DEBUG_ADAPTIVE]     max |dP| well-coupled cols {:.3e}, weak cols {:.3e}; max |dP| touching newly bad pts {:.3e}\n",
                            max_dp_strong, max_dp_weak, max_dp_newbad);
                    for (auto n = 0; n < std::min(nfree, (size_t)3); n++)
                    {
                        int f = order[n];
                        fmt::print(stderr, "[DEBUG_ADAPTIVE]       top |dP| #{}: {:.3e} {} anchor [{}] rel diag {:.3e} fit pts {} max N {:.3e}\n",
                                n, dp_col(f), free_cps[f].first == par_idx ? "parent" : fmt::format("child {}", free_cps[f].first),
                                fmt::join(free_anchors[f], ","), diag0(f) / diag_mean, nnz_col[f], maxN_col(f));
                    }
                }
#endif
            }   // parents

            fmt::print(stderr, "ResolveParentBands: {} parent(s), free cps parent {} child {}, fit pts {}, time {:.3e} s\n",
                    children_of.size(), tot_free_par, tot_free_child, tot_fit, MPI_Wtime() - t_start);
        }

#endif  // MFA_RESOLVE_PARENT_BAND

#if defined(MFA_EDGE_AVOID_GRADIENT) || defined(MFA_EDGE_AVOID_ERROR)

#ifndef MFA_EDGE_MAX_SHIFT
#define MFA_EDGE_MAX_SHIFT      -1      // max outward shift of an edge in parent knots; -1: 2 * pad
#endif

        // input points in a slab around the edge of a candidate tensor:
        // the edge hyperplane in dim j at knot K (restricted to the extents of the tensor in the other dims),
        // thickened by +/- w input points in dim j
        // calls f(dom_idx) for each such input point
        template <typename F>
        void ForEdgePoints(
                const TensorProduct<T>&     t,                          // candidate tensor
                int                         j,                          // current dimension
                KnotIdx                     K,                          // global knot idx of the edge in dim j
                int                         w,                          // half width of slab in input points
                F                           f)                          // f(size_t dom_idx)
        {
            auto& all_knot_param_idxs   = mfa_data.tmesh.all_knot_param_idxs;
            VectorXi all_npts = input.ndom_pts();
            VectorXi sub_npts(dom_dim);
            VectorXi sub_starts(dom_dim);
            long q = all_knot_param_idxs[j][K];                         // first input point at or after the edge
            for (auto i = 0; i < dom_dim; i++)
            {
                long s, e;
                if (i == j)
                {
                    s = std::max(q - w, 0L);
                    e = std::min(q + w, (long)all_npts(i) - 1);
                }
                else
                {
                    s = all_knot_param_idxs[i][t.knot_mins[i]];
                    e = std::min((long)all_knot_param_idxs[i][t.knot_maxs[i]], (long)all_npts(i) - 1);
                }
                sub_starts(i)   = s;
                sub_npts(i)     = std::max(e - s + 1, 1L);
            }
            VolIterator slab_iter(sub_npts, sub_starts, all_npts);
            VolIterator dom_iter(all_npts);
            size_t n = slab_iter.tot_iters();
#ifdef MFA_TBB
            parallel_for (blocked_range<size_t>(0, n), [&] (blocked_range<size_t>& r)
            {
                VectorXi ijk(dom_dim);
                for (auto k = r.begin(); k < r.end(); k++)
                {
                    slab_iter.idx_ijk(k, ijk);
                    f(dom_iter.ijk_idx(ijk));
                }
            });
#else
            VectorXi ijk(dom_dim);
            for (size_t k = 0; k < n; k++)
            {
                slab_iter.idx_ijk(k, ijk);
                f(dom_iter.ijk_idx(ijk));
            }
#endif
        }

        // moves interior edges of candidate tensors outward (within the parent) to positions where metric(t, j, K) <= thresh,
        // or to the position with the smallest metric within max_shift parent knots
        // edges only grow, so the candidate still covers all knots that were inserted
        template <typename M>
        void AdjustEdges(
                vector<TensorProduct<T>>&   new_tensors,                // candidate tensors
                M                           metric,                     // metric(const TensorProduct<T>& t, int j, KnotIdx K) -> T
                T                           thresh,                     // metric threshold
                int                         pad,                        // padding per side
                int                         edge_pad,                   // extra padding per side at global edge
                const char*                 name)                       // name for debug printing
        {
            auto&       tmesh           = mfa_data.tmesh;
            auto&       tensor_prods    = tmesh.tensor_prods;
            int         max_shift       = MFA_EDGE_MAX_SHIFT >= 0 ? MFA_EDGE_MAX_SHIFT : 2 * pad;

            size_t nedges = 0, nbad = 0, nmoved = 0, nfixed = 0, tot_shift = 0;

            // whether trial tensor overlaps an existing tensor deeper than its parent (other than at adjacency)
            // (tensor parent field is only maintained for candidates, so check by level)
            auto overlaps_existing = [&](const TensorProduct<T>& trial) -> bool
            {
                int par_level = tensor_prods[trial.parent].level;
                for (auto& e : tensor_prods)
                    if (e.level > par_level && tmesh.intersect(trial, e, 0, false))
                        return true;
                return false;
            };

            for (auto& t : new_tensors)
            {
                if (t.level < 0)
                    continue;
                const TensorProduct<T>& par = tensor_prods[t.parent];
                bool moved = false;

                for (auto j = 0; j < dom_dim; j++)
                {
                    for (int side = 0; side < 2; side++)                // 0: min edge, 1: max edge
                    {
                        KnotIdx& edge   = side == 0 ? t.knot_mins[j] : t.knot_maxs[j];
                        KnotIdx  limit  = side == 0 ? par.knot_mins[j] : par.knot_maxs[j];
                        int      sgn    = side == 0 ? -1 : 1;
                        if (edge == limit)                              // edge coincides with parent edge, not an interior child edge
                            continue;
                        nedges++;

                        T m = metric(t, j, edge);
                        if (m <= thresh)
                            continue;
                        nbad++;

                        KnotIdx orig    = edge;
                        KnotIdx best    = edge;
                        T       best_m  = m;
                        KnotIdx K       = edge;
                        for (auto s = 0; s < max_shift; s++)
                        {
                            if (K == limit)
                                break;
                            KnotIdx K2;
                            tmesh.knot_idx_ofst(par, K, sgn, j, false, K2);
                            if (K2 == K || (side == 0 && K2 < limit) || (side == 1 && K2 > limit))
                                break;
                            edge = K2;                                  // trial position
                            if (overlaps_existing(t))
                            {
                                edge = K;
                                break;
                            }
                            K = K2;
                            T mc = metric(t, j, K);
                            if (mc < best_m)
                            {
                                best    = K;
                                best_m  = mc;
                            }
                            if (mc <= thresh)
                                break;
                        }
                        edge = best;
                        if (best != orig)
                        {
                            moved = true;
                            nmoved++;
                            tot_shift += (side == 0) ? orig - best : best - orig;
                        }
                        if (best_m <= thresh)
                            nfixed++;
                    }
                }

                // don't leave the parent with a small remainder next to a moved edge
                if (moved)
                {
                    TensorProduct<T> trial = t;
                    tmesh.clamp_to_parent(trial, pad, edge_pad);
                    if (!overlaps_existing(trial))
                        t = trial;
                }
            }

#ifdef MFA_DEBUG_ADAPTIVE
            fmt::print(stderr, "[DEBUG_ADAPTIVE] AdjustEdges({}): interior edges {} over thresh {} moved {} now under thresh {} "
                    "total shift (knot idxs) {} thresh {:.3e}\n", name, nedges, nbad, nmoved, nfixed, tot_shift, thresh);
#endif
        }

#endif  // MFA_EDGE_AVOID_GRADIENT || MFA_EDGE_AVOID_ERROR

#ifdef MFA_EDGE_AVOID_ERROR

#ifndef MFA_EDGE_ERR_FACTOR
#define MFA_EDGE_ERR_FACTOR     1.0     // edge is bad if current model error near the edge > factor * err_limit
#endif

        vector<T>   edge_errs_;                                         // normalized error of current model at all input points

        // decodes all input points with the current model and caches their normalized errors in edge_errs_
        // must be called before Refine inserts knots for the next level: decoding after knot insertion and before
        // AddNewTensors was observed to be ~1000x slower per point (likely due to inserted knots not yet in any tensor)
        void ComputeEdgeErrors(const VectorX<T>& extents)               // extents for normalizing (size 0: do not normalize)
        {
            VectorX<T>  ext     = extents.size() ? extents : VectorX<T>::Ones(input.pt_dim);
            int         pdim    = mfa_data.max_dim - mfa_data.min_dim + 1;
            Decoder<T>  decoder(mfa_data, 0);
            VolIterator dom_iter(input.ndom_pts());
            size_t      npts    = dom_iter.tot_iters();
            edge_errs_.resize(npts);

            auto err_at = [&](size_t i, VectorXi& ijk, VectorX<T>& param, VectorX<T>& cpt)
            {
                dom_iter.idx_ijk(i, ijk);
                for (auto j = 0; j < dom_dim; j++)
                    param(j) = input.params->param_grid[j][ijk(j)];
                decoder.VolPt_tmesh(param, cpt);
                T e = 0.0;
                for (auto j = 0; j < pdim; j++)
                    e = std::max(e, fabs(cpt(j) - input.domain(i, mfa_data.min_dim + j)) / ext(mfa_data.min_dim + j));
                edge_errs_[i] = e;
            };

#ifdef MFA_TBB
            parallel_for (blocked_range<size_t>(0, npts), [&] (blocked_range<size_t>& r)
            {
                VectorXi ijk(dom_dim);
                VectorX<T> param(dom_dim), cpt(pdim);
                for (auto i = r.begin(); i < r.end(); i++)
                    err_at(i, ijk, param, cpt);
            });
#else
            VectorXi ijk(dom_dim);
            VectorX<T> param(dom_dim), cpt(pdim);
            for (size_t i = 0; i < npts; i++)
                err_at(i, ijk, param, cpt);
#endif
        }

        // moves interior edges of candidate tensors outward (within the parent) away from input points
        // where the current model error is high, so that the blending region between child and parent
        // does not lie where the parent is already bad
        // uses errors cached by ComputeEdgeErrors()
        void AdjustEdgesAvoidError(
                vector<TensorProduct<T>>&   new_tensors,                // candidate tensors
                T                           err_limit,                  // normalized error limit
                int                         pad,                        // padding per side
                int                         edge_pad)                   // extra padding per side at global edge
        {
            auto metric = [&](const TensorProduct<T>& t, int j, KnotIdx K) -> T
            {
                int w = mfa_data.p(j) + 1;
#ifdef MFA_TBB
                enumerable_thread_specific<T> thread_max(0.0);
                ForEdgePoints(t, j, K, w, [&](size_t idx) { thread_max.local() = std::max(thread_max.local(), edge_errs_[idx]); });
                T m = 0.0;
                for (auto& v : thread_max)
                    m = std::max(m, v);
                return m;
#else
                T m = 0.0;
                ForEdgePoints(t, j, K, w, [&](size_t idx) { m = std::max(m, edge_errs_[idx]); });
                return m;
#endif
            };

            AdjustEdges(new_tensors, metric, MFA_EDGE_ERR_FACTOR * err_limit, pad, edge_pad, "error");
        }

#endif  // MFA_EDGE_AVOID_ERROR

#ifdef MFA_EDGE_AVOID_GRADIENT

#ifndef MFA_EDGE_STEEP_FACTOR
#define MFA_EDGE_STEEP_FACTOR   2.0     // edge is steep if normalized 2nd difference of input > factor * err_limit
#endif

        // steepness of input data near the edge of a candidate tensor
        // max over the input points on the edge hyperplane (within the extents of the tensor in the other dims)
        // and within +/- p input points of the edge, of the normalized 2nd difference in the current dim
        T EdgeSteepness(
                const TensorProduct<T>&     t,                          // candidate tensor
                int                         j,                          // current dimension
                KnotIdx                     K,                          // global knot idx of the edge in dim j
                const VectorX<T>&           ext)                        // extents for normalizing
        {
            auto& tmesh                 = mfa_data.tmesh;
            auto& all_knot_param_idxs   = tmesh.all_knot_param_idxs;
            auto& p                     = mfa_data.p;

            VectorXi all_npts = input.ndom_pts();
            VectorXi sub_npts(dom_dim);
            VectorXi sub_starts(dom_dim);
            for (auto i = 0; i < dom_dim; i++)
            {
                if (i == j)
                {
                    sub_starts(i)   = 0;
                    sub_npts(i)     = 1;
                    continue;
                }
                long s = all_knot_param_idxs[i][t.knot_mins[i]];
                long e = std::min((long)all_knot_param_idxs[i][t.knot_maxs[i]], (long)all_npts(i) - 1);
                sub_starts(i)   = s;
                sub_npts(i)     = std::max(e - s + 1, 1L);
            }

            long q = all_knot_param_idxs[j][K];                         // first input point at or after the edge
            int  w = p(j);
            VolIterator hyper_iter(sub_npts, sub_starts, all_npts);     // input points on the edge hyperplane
            VolIterator dom_iter(all_npts);
            VectorXi    ijk(dom_dim);
            T           max_steep = 0.0;
            while (!hyper_iter.done())
            {
                for (auto i = 0; i < dom_dim; i++)
                    ijk(i) = hyper_iter.idx_dim(i);
                for (long r = q - w; r <= q + w; r++)
                {
                    if (r < 1 || r > all_npts(j) - 2)
                        continue;
                    ijk(j) = r - 1;
                    size_t i0 = dom_iter.ijk_idx(ijk);
                    ijk(j) = r;
                    size_t i1 = dom_iter.ijk_idx(ijk);
                    ijk(j) = r + 1;
                    size_t i2 = dom_iter.ijk_idx(ijk);
                    for (auto c = mfa_data.min_dim; c <= mfa_data.max_dim; c++)
                    {
                        T d2 = fabs(input.domain(i2, c) - 2 * input.domain(i1, c) + input.domain(i0, c)) / ext(c);
                        max_steep = std::max(max_steep, d2);
                    }
                }
                hyper_iter.incr_iter();
            }
            return max_steep;
        }

        // moves interior edges of candidate tensors outward (within the parent) away from steep input data,
        // so that the blending region between child and parent does not lie on a sharp feature
        // edges only grow, so the candidate still covers all knots that were inserted
        void AdjustEdgesAvoidSteep(
                vector<TensorProduct<T>>&   new_tensors,                // candidate tensors
                const VectorX<T>&           extents,                    // extents for normalizing (size 0: do not normalize)
                T                           err_limit,                  // normalized error limit
                int                         pad,                        // padding per side
                int                         edge_pad)                   // extra padding per side at global edge
        {
            VectorX<T>  ext     = extents.size() ? extents : VectorX<T>::Ones(input.pt_dim);
            auto metric = [&](const TensorProduct<T>& t, int j, KnotIdx K) -> T { return EdgeSteepness(t, j, K, ext); };
            AdjustEdges(new_tensors, metric, MFA_EDGE_STEEP_FACTOR * err_limit, pad, edge_pad, "gradient");
        }

#endif  // MFA_EDGE_AVOID_GRADIENT

#ifdef MFA_DEBUG_ADAPTIVE
        // debug: decode all input points and report true global max error, the worst point,
        // and how the over-limit points are distributed among the (deepest) tensors containing them
        // decodes all input points and returns their normalized errors (debug only)
        void DebugAllErrors(
                const VectorX<T>&   extents,                            // extents for normalizing error
                vector<T>&          errs)                               // (output) normalized error at each input point
        {
            int             pdim    = mfa_data.max_dim - mfa_data.min_dim + 1;
            VectorX<T>      ext     = extents.size() ? extents : VectorX<T>::Ones(input.pt_dim);
            Decoder<T>      decoder(mfa_data, 0);
            VolIterator     dom_iter(input.ndom_pts());
            size_t          npts    = dom_iter.tot_iters();
            errs.resize(npts);
            auto err_at = [&](size_t i, VectorXi& ijk, VectorX<T>& param, VectorX<T>& cpt)
            {
                dom_iter.idx_ijk(i, ijk);
                for (auto j = 0; j < dom_dim; j++)
                    param(j) = input.params->param_grid[j][ijk(j)];
                decoder.VolPt_tmesh(param, cpt);
                T e = 0.0;
                for (auto j = 0; j < pdim; j++)
                    e = std::max(e, fabs(cpt(j) - input.domain(i, mfa_data.min_dim + j)) / ext(mfa_data.min_dim + j));
                errs[i] = e;
            };
#ifdef MFA_TBB
            parallel_for (blocked_range<size_t>(0, npts), [&] (blocked_range<size_t>& r)
            {
                VectorXi ijk(dom_dim);
                VectorX<T> param(dom_dim), cpt(pdim);
                for (auto i = r.begin(); i < r.end(); i++)
                    err_at(i, ijk, param, cpt);
            });
#else
            VectorXi ijk(dom_dim);
            VectorX<T> param(dom_dim), cpt(pdim);
            for (size_t i = 0; i < npts; i++)
                err_at(i, ijk, param, cpt);
#endif
        }

        // debug: compares errors at two stages and reports points that went from good to bad and bad to good,
        // grouped by the deepest tensor containing them (with bounding box in input point indices)
        void DebugStageDiff(
                const char*         name,                               // name of the stage between before and after
                const vector<T>&    before,                             // errors before the stage
                const vector<T>&    after,                              // errors after the stage
                T                   err_limit)
        {
            auto&       tmesh   = mfa_data.tmesh;
            VolIterator dom_iter(input.ndom_pts());
            size_t      npts    = before.size();
            size_t      ntens   = tmesh.tensor_prods.size();
            vector<size_t>          nworse(ntens, 0), nbetter(ntens, 0);
            vector<T>               max_after(ntens, 0.0), max_before(ntens, 0.0);
            vector<vector<int>>     bmin(ntens, vector<int>(dom_dim, INT_MAX)), bmax(ntens, vector<int>(dom_dim, -1));
            size_t                  tot_worse = 0, tot_better = 0;
            T                       gmax_before = 0.0, gmax_after = 0.0;
            VectorXi    ijk(dom_dim);
            VectorX<T>  param(dom_dim);
            for (size_t i = 0; i < npts; i++)
            {
                gmax_before = std::max(gmax_before, before[i]);
                gmax_after  = std::max(gmax_after, after[i]);
                bool worse  = before[i] <= err_limit && after[i] > err_limit;
                bool better = before[i] > err_limit && after[i] <= err_limit;
                if (!worse && !better)
                    continue;
                dom_iter.idx_ijk(i, ijk);
                for (auto j = 0; j < dom_dim; j++)
                    param(j) = input.params->param_grid[j][ijk(j)];
                TensorIdx t = tmesh.find_tensor(param);
                if (better)
                {
                    nbetter[t]++;
                    tot_better++;
                    continue;
                }
                nworse[t]++;
                tot_worse++;
                max_after[t]    = std::max(max_after[t], after[i]);
                max_before[t]   = std::max(max_before[t], before[i]);
                for (auto j = 0; j < dom_dim; j++)
                {
                    bmin[t][j] = std::min(bmin[t][j], (int)ijk(j));
                    bmax[t][j] = std::max(bmax[t][j], (int)ijk(j));
                }
            }
            fmt::print(stderr, "[DEBUG_ADAPTIVE] stage '{}': global max {:.4e} -> {:.4e}; good->bad {} bad->good {}\n",
                    name, gmax_before, gmax_after, tot_worse, tot_better);
            for (auto t = 0; t < ntens; t++)
                if (nworse[t])
                    fmt::print(stderr, "[DEBUG_ADAPTIVE]   tensor {} level {} nchildren {}: good->bad {} (bad->good {}) max err after {:.4e} "
                            "bbox ijk [{}]-[{}]\n", t, tmesh.tensor_prods[t].level, tmesh.tensor_prods[t].children.size(),
                            nworse[t], nbetter[t], max_after[t], fmt::join(bmin[t], ","), fmt::join(bmax[t], ","));
        }

        void DebugGlobalError(
                const VectorX<T>&   extents,                            // extents for normalizing error
                T                   err_limit = 1e-2)                   // error limit for counting bad points
        {
            auto&           tmesh   = mfa_data.tmesh;
            int             pdim    = mfa_data.max_dim - mfa_data.min_dim + 1;
            VectorX<T>      ext     = extents.size() ? extents : VectorX<T>::Ones(input.pt_dim);
            Decoder<T>      decoder(mfa_data, 0);
            VolIterator     dom_iter(input.ndom_pts());
            size_t          npts    = dom_iter.tot_iters();
            vector<T>       errs(npts);

#ifdef MFA_TBB
            parallel_for (blocked_range<size_t>(0, npts), [&] (blocked_range<size_t>& r)
            {
                VectorXi ijk(dom_dim);
                VectorX<T> param(dom_dim), cpt(pdim);
                for (auto i = r.begin(); i < r.end(); i++)
                {
                    dom_iter.idx_ijk(i, ijk);
                    for (auto j = 0; j < dom_dim; j++)
                        param(j) = input.params->param_grid[j][ijk(j)];
                    decoder.VolPt_tmesh(param, cpt);
                    T e = 0.0;
                    for (auto j = 0; j < pdim; j++)
                        e = std::max(e, fabs(cpt(j) - input.domain(i, mfa_data.min_dim + j)) / ext(mfa_data.min_dim + j));
                    errs[i] = e;
                }
            });
#else
            VectorXi ijk(dom_dim);
            VectorX<T> param(dom_dim), cpt(pdim);
            for (auto i = 0; i < npts; i++)
            {
                dom_iter.idx_ijk(i, ijk);
                for (auto j = 0; j < dom_dim; j++)
                    param(j) = input.params->param_grid[j][ijk(j)];
                decoder.VolPt_tmesh(param, cpt);
                T e = 0.0;
                for (auto j = 0; j < pdim; j++)
                    e = std::max(e, fabs(cpt(j) - input.domain(i, mfa_data.min_dim + j)) / ext(mfa_data.min_dim + j));
                errs[i] = e;
            }
#endif

            // statistics
            size_t worst = 0, nbad = 0;
            vector<size_t>  bad_per_tensor(tmesh.tensor_prods.size(), 0);
            vector<T>       max_per_tensor(tmesh.tensor_prods.size(), 0.0);
            vector<size_t>  bnd_hist(10, 0);                            // bad points by distance to interior tensor boundary (9 = >= 9 or none)
            VectorXi ijk2(dom_dim);
            VectorX<T> param2(dom_dim);
            for (auto i = 0; i < npts; i++)
            {
                if (errs[i] > errs[worst])
                    worst = i;
                if (errs[i] > err_limit)
                {
                    nbad++;
                    dom_iter.idx_ijk(i, ijk2);
                    for (auto j = 0; j < dom_dim; j++)
                        param2(j) = input.params->param_grid[j][ijk2(j)];
                    TensorIdx tidx = tmesh.find_tensor(param2);
                    bad_per_tensor[tidx]++;

                    // distance (in input points) to nearest interior (non-global) boundary of the containing tensor
                    auto& tt = tmesh.tensor_prods[tidx];
                    int dist = INT_MAX;
                    for (auto j = 0; j < dom_dim; j++)
                    {
                        if (tt.knot_mins[j] > 0)
                            dist = std::min(dist, (int)ijk2(j) - (int)tmesh.all_knot_param_idxs[j][tt.knot_mins[j]]);
                        if (tt.knot_maxs[j] < tmesh.all_knots[j].size() - 1)
                            dist = std::min(dist, (int)tmesh.all_knot_param_idxs[j][tt.knot_maxs[j]] - (int)ijk2(j));
                    }
                    bnd_hist[std::min(dist, 9)]++;
                    max_per_tensor[tidx] = std::max(max_per_tensor[tidx], errs[i]);
                }
            }
            dom_iter.idx_ijk(worst, ijk2);
            for (auto j = 0; j < dom_dim; j++)
                param2(j) = input.params->param_grid[j][ijk2(j)];
            TensorIdx wt = tmesh.find_tensor(param2);
            fmt::print(stderr, "[DEBUG_ADAPTIVE] global after adding level: tensors {} max norm err {:.4e} at ijk [{}] param [{}] "
                    "in tensor {} (level {}, children {}); points > {:.1e}: {} of {}\n",
                    tmesh.tensor_prods.size(), errs[worst], fmt::join(ijk2, ","), fmt::join(param2, ","),
                    wt, tmesh.tensor_prods[wt].level, tmesh.tensor_prods[wt].children.size(), err_limit, nbad, npts);
            fmt::print(stderr, "[DEBUG_ADAPTIVE]   bad pts by distance (input pts) to interior boundary of containing tensor [0..8, >=9]: [{}]\n",
                    fmt::join(bnd_hist, ","));

            // regressions: points that were within the limit in the previous round and are now over it
            static vector<T> prev_errs;
            if (prev_errs.size() == npts)
            {
                size_t nnew = 0, nnew_parent = 0;
                T max_new = 0.0;
                size_t worst_new = 0;
                for (auto i = 0; i < npts; i++)
                {
                    if (prev_errs[i] <= err_limit && errs[i] > err_limit)
                    {
                        nnew++;
                        dom_iter.idx_ijk(i, ijk2);
                        for (auto j = 0; j < dom_dim; j++)
                            param2(j) = input.params->param_grid[j][ijk2(j)];
                        if (tmesh.tensor_prods[tmesh.find_tensor(param2)].children.size())
                            nnew_parent++;          // deepest tensor has children, ie, point is in a parent region outside children
                        if (errs[i] > max_new)
                        {
                            max_new = errs[i];
                            worst_new = i;
                        }
                    }
                }
                dom_iter.idx_ijk(worst_new, ijk2);
                fmt::print(stderr, "[DEBUG_ADAPTIVE]   regressions (good last round, bad now): {} ({} outside children in a parent region), "
                        "worst {:.4e} (was {:.4e}) at ijk [{}]\n", nnew, nnew_parent, max_new, prev_errs[worst_new], fmt::join(ijk2, ","));
            }
            prev_errs = errs;

            // neighborhood of worst point: input value and normalized error
            {
                int ri = 4;
                VectorXi nijk(dom_dim);
                fmt::print(stderr, "[DEBUG_ADAPTIVE]   neighborhood of worst point (rows = j, cols = i): input value / norm err\n");
                for (int dj = -2; dj <= 4; dj++)
                {
                    int jj = ijk2(1) + dj;
                    if (dom_dim < 2 || jj < 0 || jj >= input.ndom_pts(1))
                        continue;
                    fmt::print(stderr, "[DEBUG_ADAPTIVE]   j={:3d}:", jj);
                    for (int di = -ri; di <= ri; di++)
                    {
                        int ii = ijk2(0) + di;
                        if (ii < 0 || ii >= input.ndom_pts(0))
                            continue;
                        nijk(0) = ii; nijk(1) = jj;
                        size_t idx = dom_iter.ijk_idx(nijk);
                        fmt::print(stderr, " {:8.3f}/{:.3f}", input.domain(idx, mfa_data.min_dim), errs[idx]);
                    }
                    fmt::print(stderr, "\n");
                }
            }
            for (auto t = 0; t < tmesh.tensor_prods.size(); t++)
                if (bad_per_tensor[t])
                {
                    auto& tt = tmesh.tensor_prods[t];
                    vector<size_t> pmin(dom_dim), pmax(dom_dim);
                    for (auto j = 0; j < dom_dim; j++)
                    {
                        pmin[j] = tmesh.all_knot_param_idxs[j][tt.knot_mins[j]];
                        pmax[j] = tmesh.all_knot_param_idxs[j][tt.knot_maxs[j]];
                    }
                    fmt::print(stderr, "[DEBUG_ADAPTIVE]     tensor {} level {} parent {} nchildren {} knot_mins [{}] knot_maxs [{}] "
                            "input idx mins [{}] maxs [{}]: bad pts {} max err {:.4e}\n",
                            t, tt.level, tt.parent, tt.children.size(),
                            fmt::join(tt.knot_mins, ","), fmt::join(tt.knot_maxs, ","),
                            fmt::join(pmin, ","), fmt::join(pmax, ","), bad_per_tensor[t], max_per_tensor[t]);
                }

            // bounding box of bad points in each tensor
            {
                size_t ntens = tmesh.tensor_prods.size();
                vector<vector<int>> bmin(ntens, vector<int>(dom_dim, INT_MAX)), bmax(ntens, vector<int>(dom_dim, -1));
                for (size_t i = 0; i < npts; i++)
                {
                    if (errs[i] <= err_limit)
                        continue;
                    dom_iter.idx_ijk(i, ijk2);
                    for (auto j = 0; j < dom_dim; j++)
                        param2(j) = input.params->param_grid[j][ijk2(j)];
                    TensorIdx t = tmesh.find_tensor(param2);
                    for (auto j = 0; j < dom_dim; j++)
                    {
                        bmin[t][j] = std::min(bmin[t][j], (int)ijk2(j));
                        bmax[t][j] = std::max(bmax[t][j], (int)ijk2(j));
                    }
                }
                for (auto t = 0; t < ntens; t++)
                    if (bad_per_tensor[t])
                        fmt::print(stderr, "[DEBUG_ADAPTIVE]     tensor {} bad pts bbox ijk [{}]-[{}]\n",
                                t, fmt::join(bmin[t], ","), fmt::join(bmax[t], ","));
            }
        }
#endif

        // print max error, compression factor, and any pother stats at the end of an adaptive iteration
        void PrintAdaptiveStats(
                const ErrorStats<T>&    error_stats)
        {
            // compute compression
            float in_coords = (input.npts) * (input.pt_dim);
            float out_coords = 0.0;
            for (auto i = 0; i < mfa_data.tmesh.tensor_prods.size(); i++)
                out_coords += mfa_data.tmesh.tensor_prods[i].ctrl_pts.rows() *
                    mfa_data.tmesh.tensor_prods[i].ctrl_pts.cols();
            for (auto j = 0; j < mfa_data.tmesh.all_knots.size(); j++)
                out_coords += mfa_data.tmesh.all_knots[j].size();
            float compression = in_coords / out_coords;

            T rms_abs_err = sqrt(error_stats.sum_sq_abs_errs / (input.domain.rows()));
            T rms_norm_err = sqrt(error_stats.sum_sq_norm_errs / (input.domain.rows()));

            fmt::print(stderr, "\n----- estimates of current variable of current model -----\n");
            fmt::print(stderr, "estimated max_err               = {:.6e}\n", error_stats.max_abs_err);
            fmt::print(stderr, "estimated normalized max_err    = {:.6e}\n", error_stats.max_norm_err);
            fmt::print(stderr, "estimated RMS error             = {:.6e}\n", rms_abs_err);
            fmt::print(stderr, "estimated normalized RMS error  = {:.6e}\n", rms_norm_err);
            fmt::print(stderr, "estimated compression ratio     = {:.2f}\n", compression);
            fmt::print(stderr, "-----------------------------------------------------------\n");
        }

#ifndef      MFA_NO_WEIGHTS

        bool Weights(
                int                 k,              // current dimension
                const MatrixX<T>&   Q,              // input points
                const MatrixX<T>&   N,              // basis functions
                const MatrixX<T>&   NtN,            // N^T * N
                int                 curve_id,       // debugging
                VectorX<T>&         weights)        // (output) weights
        {
            bool success;

            // Nt, NtNi
            // TODO: offer option of saving time or space by comuting Nt and NtN each time it is needed?
            MatrixX<T> Nt   = N.transpose();
            MatrixX<T> NtNi = NtN.partialPivLu().inverse();

            int pt_dim = mfa_data.max_dim - mfa_data.min_dim + 1;                     // dimensionality of input and control points (domain and range)

            MatrixX<T> NtQ2  = MatrixX<T>::Zero(Nt.rows(),   Nt.cols());    // N^T * Q^2
            MatrixX<T> NtQ   = MatrixX<T>::Zero(Nt.rows(),   Nt.cols());    // N^T * Q
            MatrixX<T> NtQ2N = MatrixX<T>::Zero(NtN.rows(),  NtN.cols());   // N^T * Q^2 * N
            MatrixX<T> NtQN  = MatrixX<T>::Zero(NtN.rows(),  NtN.cols());   // N^T * Q   * N

            // temporary matrices NtQ and NtQ2
            for (auto i = 0; i < Nt.cols(); i++)
            {
                NtQ.col(i)  = Nt.col(i) * Q(i, pt_dim - 1);
                NtQ2.col(i) = Nt.col(i) * Q(i, pt_dim - 1) * Q(i, pt_dim - 1);
            }

            // final matrices NtQN and NtQ2N
            NtQN  = NtQ  * N;
            NtQ2N = NtQ2 * N;

            // compute the matrix M according to eq.3 and eq. 4 of M&K95
            MatrixX<T> M = NtQ2N - NtQN * NtNi * NtQN;

            // debug: output the matrix M
            //     fmt::print(stderr, "M:\n{}\n", print_mat(M));
            //     Eigen::IOFormat OctaveFmt(Eigen::StreamPrecision, 0, ", ", ";\n", "", "", "[", "]");
            //     ofstream M_out;
            //     M_out.open("M.txt");
            //     M_out << M.format(OctaveFmt) << endl;
            //     M_out.close();

            // compute the eigenvalues and eigenvectors of M (eq. 9 of M&K95)
            // NB: M is self-adjoint (ie, real and symmetric)
            // Eigen's SelfAdjointEigenSolver is faster than its normal EigenSolver in this case
            Eigen::SelfAdjointEigenSolver<MatrixX<T>> eigensolver(M);
            if (eigensolver.info() != Eigen::Success)
            {
                fmt::print(stderr, "ERROR: Encoder::Weights(), computing eigenvalues of M failed, perhaps M is not self-adjoint?\n");
                return false;
            }

            const MatrixX<T>& EV    = eigensolver.eigenvectors();          // typing shortcut
            const VectorX<T>& evals = eigensolver.eigenvalues();           // typing shortcut

            // eigenvalues should be positive and distinct
            for (auto i = 0; i < evals.size() - 1; i++)
                if (evals(i) == 0.0 || evals(i) == evals(i + 1))
                {
                    fmt::print(stderr, "WARNING: Weights(): eigenvalues should be positive and distinct.\n");
                    fmt::print(stderr, "         Aborting weights calculation\n");
                    return false;
                }

            // if smallest eigenvector is all positive or all negative, those are the weights
            if ( (EV.col(0).array() > 0.0).all() )
            {
                weights = EV.col(0);
                weights *= (1.0 / weights.maxCoeff());  // scale to max weight = 1
                success = true;
            }
            else if ( (EV.col(0).array() < 0.0).all() )
            {
                weights = -EV.col(0);
                weights *= (1.0 / weights.maxCoeff());  // scale to max weight = 1
                success = true;
            }

            // if smallest eigenvector is mixed sign, then expand eigen space
            else
            {
                //         fmt::print(stderr, "\nExpanding eigenspace using linear solver\n");
                success      = false;
                T min_weight = 1.0;
                T max_weight = 1.0e4;
                // minimum eigenvector element, if less, clamp to 0.0 (between 1e-6 and 1e-12 seems to help)
                T min_ev_val = 1.0e-12;

                auto nweights = weights.size();

                // column indices
                vector<int> col_idx(2 * nweights);
                for (auto j = 0; j < 2 * nweights; j++)
                    col_idx[j] = j;

                ClpSimplex model;                           // simplex method, ~10X faster than interior point
                //         ClpInterior model;                          // interior point method
                model.resize(2 * nweights, 0);              // all the rows and no columns (columns are added incrementally)

                // row upper bounds
                for (auto i = 0; i < nweights; i++)
                {
                    model.setRowUpper(i, max_weight);
                    model.setRowUpper(nweights + i, -min_weight);
                }

                // first column of the matrix
                vector<double> newcol(nweights * 2);
                for (auto j = 0; j < nweights; j++)
                {
                    newcol[j]            = fabs(EV(j, 0)) < min_ev_val ? 0.0 : EV(j, 0);
                    newcol[nweights + j] = -newcol[j];
                }
                model.addColumn(2 * nweights, &col_idx[0], &newcol[0], -COIN_DBL_MAX, COIN_DBL_MAX);

                for (auto i = 2; i <= EV.cols(); i++)        // expand from 2 eigenvectors to all, one at a time
                {
                    // add another column
                    for (auto j = 0; j < nweights; j++)
                    {
                        newcol[j]            = fabs(EV(j, i - 1)) < min_ev_val ? 0.0 : EV(j, i - 1);
                        newcol[nweights + j] = -newcol[j];
                    }
                    model.addColumn(2 * nweights, &col_idx[0], &newcol[0], -COIN_DBL_MAX, COIN_DBL_MAX);

                    // solve
                    model.setLogLevel(0);
                    model.initialSolve();               // simplex method, ~10X faster than interior point
                    //             model.primalDual();              // interior point method

                    if (!model.isProvenPrimalInfeasible() && !model.isIterationLimitReached())
                    {
                        // copy out the solution
                        VectorX<T>    solved_weights = VectorX<T>::Zero(nweights);
                        int           ncols          = model.getNumCols();
                        const double* colSol         = model.getColSolution();
                        for (auto k = 0; k < ncols; k++)
                            solved_weights += colSol[k] * EV.col(k);

                        // check if the solution was found successfully
                        if ( (solved_weights.array() > 0.0).all() )
                        {
                            weights = solved_weights;
                            weights *= (1.0 / weights.maxCoeff());  // scale to max weight = 1
                            success = true;
                            if (verbose >= 2)
                                fmt::print(stderr, "DEBUG: curve {}: successful linear solve from {} eigenvectors\n", curve_id, i);
                        }
                    }

                    if (success)
                        break;
                }                                               // increasing number of eigenvectors

                if (!success)
                {
                    weights = VectorX<T>::Ones(nweights);
                    if (verbose >= 2)
                        fmt::print(stderr, "DEBUG: curve %d: linear solver could not find positive weights; setting to 1\n", curve_id);
                }
            }                                                   // else need to expand eigenspace

            return success;
        }

#endif

        // computes right hand side vector of P&T eq. 9.63 and 9.67, p. 411-412 for a curve from the
        // original input domain points
        // includes multiplication by weights
        // R is column vector of n + 1 elements, each element multiple coordinates of the input points
        void RHS(
                int                 cur_dim,  // current dimension
                const MatrixX<T>&   N,        // matrix of basis function coefficients
                MatrixX<T>&         R,        // (output) residual matrix allocated by caller
                const VectorX<T>&   weights,  // precomputed weights for n + 1 control points on this curve
                int                 co)       // index of starting domain pt in current curve
        {
            int last   = R.cols() - 1;                                          // column of range value TODO: weighing only the last column does not make much sense in the split model
            MatrixX<T> Rk(N.rows(), mfa_data.max_dim - mfa_data.min_dim + 1);   // one row for each input point
            VectorX<T> denom(N.rows());                                         // rational denomoninator for param of each input point

            for (int k = 0; k < N.rows(); k++)                                  // for all input points
            {
                denom(k) = (N.row(k).cwiseProduct(weights.transpose())).sum();
#ifdef UNCLAMPED_KNOTS
                if (denom(k) == 0.0)
                    denom(k) = 1.0;
#endif
                Rk.row(k) = input.domain.block(co + k * input.g.ds[cur_dim], mfa_data.min_dim, 1, mfa_data.max_dim - mfa_data.min_dim + 1);
            }

#ifdef WEIGH_ALL_DIMS                                                           // weigh all dimensions
            // compute the matrix R (one row for each control point)
            for (int i = 0; i < N.cols(); i++)
                for (int j = 0; j < R.cols(); j++)
                    // using array() for element-wise multiplication, which is what we want (not matrix mult.)
                    R(i, j) =
                        (N.col(i).array() *                                     // ith basis functions for input pts
                         weights(i) / denom.array() *                           // rationalized
                         Rk.col(j).array()).sum();                              // input points
#else                                                                           // don't weigh domain coordinate (only range)
            // debug
//             fmt::print(stderr, "N in RHS:\n{}\n", print_mat(N));
//             fmt::print(stderr, "weights in RHS:\n{}\n", print_vec(weights));
//             fmt::print(stderr, "denom in RHS:\n{}\n", print_vec(denom));

            // compute the matrix R (one row for each control point)
            for (int i = 0; i < N.cols(); i++)
            {
                // using array() for element-wise multiplication, which is what we want (not matrix mult.)
                for (int j = 0; j < R.cols() - 1; j++)
                    R(i, j) =
                        (N.col(i).array() *                                     // ith basis functions for input pts
                         Rk.col(j).array()).sum();                              // input points
                R(i, last) =
                    (N.col(i).array() *                                         // ith basis functions for input pts
                     weights(i) / denom.array() *                               // rationalized
                     Rk.col(last).array()).sum();                               // input points
            }
#endif

            // debug
//             fmt::print(stderr, "Rk:\n{}\n", print_mat(Rk));
//             fmt::print(stderr, "R:\n{}\n", print_mat(R));
        }


        // computes right hand side vector of P&T eq. 9.63 and 9.67, p. 411-412 for a curve from a
        // new set of input points, not the default input domain
        // includes multiplication by weights
        // R is column vector of n + 1 elements, each element multiple coordinates of the input points
        void RHS(
                int                 cur_dim,  // current dimension
                const MatrixX<T>&   in_pts,   // input points (not the default domain stored in the mfa)
                const MatrixX<T>&   N,        // matrix of basis function coefficients
                MatrixX<T>&         R,        // (output) residual matrix allocated by caller
                const VectorX<T>&   weights,  // precomputed weights for n + 1 control points on this curve
                int                 co,       // index of starting input pt in current curve
                int                 cs)       // stride of input pts in current curve
        {
            int last   = R.cols() - 1;                                          // column of range value TODO: weighing only the last column does not make much sense in the split model
            MatrixX<T> Rk(N.rows(), mfa_data.max_dim - mfa_data.min_dim + 1);   // one row for each input point
            VectorX<T> denom(N.rows());                                         // rational denomoninator for param of each input point

            for (int k = 0; k < N.rows(); k++)
            {
                denom(k) = (N.row(k).cwiseProduct(weights.transpose())).sum();
                Rk.row(k) = in_pts.row(co + k * cs);
            }

#ifdef WEIGH_ALL_DIMS                                                           // weigh all dimensions
            // compute the matrix R (one row for each control point)
            for (int i = 0; i < N.cols(); i++)
                for (int j = 0; j < R.cols(); j++)
                    // using array() for element-wise multiplication, which is what we want (not matrix mult.)
                    R(i, j) =
                        (N.col(i).array() *                                     // ith basis functions for input pts
                         weights(i) / denom.array() *                           // rationalized
                         Rk.col(j).array()).sum();                              // input points
#else                                                                           // don't weigh domain coordinate (only range)
            // compute the matrix R (one row for each control point)
            for (int i = 0; i < N.cols(); i++)
            {
                // using array() for element-wise multiplication, which is what we want (not matrix mult.)
                for (int j = 0; j < R.cols() - 1; j++)
                    R(i, j) =
                        (N.col(i).array() *                                     // ith basis functions for input pts
                         Rk.col(j).array()).sum();                              // input points
                R(i, last) =
                    (N.col(i).array() *                                         // ith basis functions for input pts
                     weights(i) / denom.array() *                               // rationalized
                     Rk.col(last).array()).sum();                               // input points
            }
#endif

            // debug
            //     fmt::print(stderr, "R:\n{}\n", print_mat(R));
        }

        // computes right hand side vector for encoding a tensor product in unified-dimensional form
        // NOTE: Does not support weights
        void RHSUnified(
            // const vector<size_t>&   start_idxs,
            // const vector<size_t>&   end_idxs,
            SparseMatrixX<T>&       Nt,
            MatrixX<T>&             R)
        {
            // REQUIRED for TMesh
            // VectorXi ndom_pts(dom_dim);
            // VectorXi dom_starts(dom_dim);
            // for (auto k = 0; k < dom_dim; k++)
            // {
            //     ndom_pts(k)     = end_idxs[k] - start_idxs[k] + 1;
            //     dom_starts(k)   = start_idxs[k];
            // }

            if (R.cols() != mfa_data.dim())
            {
                fmt::print(stderr, "ERROR: Incorrect matrix dimensions in RHSUnified (cols)\n");
                fmt::print(stderr, "       R.cols() = {}, mfa_data.dim() = {}\n", R.cols(), mfa_data.dim());
                exit(1);
            }
            if (R.rows() != input.npts)
            {
                fmt::print(stderr, "Error: Incorrect matrix dimensions in RHSUnified (rows)\n");
                fmt::print(stderr, "       R.rows() = {}, input.npts = {}\n", R.rows(), input.npts);
                exit(1);
            }   

            VectorX<T> pt_coords(mfa_data.dim());
            for (auto input_it = input.begin(); input_it != input.end(); ++input_it)
            {
                // extract coordinates in dimension min_dim<-->max_dim and place in pt_coords
                input_it.coords(pt_coords, mfa_data.min_dim, mfa_data.max_dim);
                R.row(input_it.idx()) = pt_coords;
            }

            R = Nt * R;
        }

        // computes right hand side vector for encoding one tensor product of control points
        // takes subset of original input points
        // solves all dimensions at once (not seperable dimensions)
        // allows for additional constraints
        // no weights as yet
        // R is column vector of n elements, each element multiple coordinates of the input points
        void RHSTensor(
                const MatrixX<T>&       N,          // matrix of basis function coefficients
                const vector<size_t>&   start_idxs, // starting indices of subset of domain points
                const vector<size_t>&   end_idxs,   // ending indices of subset of domain points
                const TensorProduct<T>& t,          // current tensor product
                MatrixX<T>&             R)          // (output) residual matrix allocated by caller
        {
            VectorXi ndom_pts(dom_dim);
            VectorXi dom_starts(dom_dim);
            for (auto k = 0; k < dom_dim; k++)
            {
                ndom_pts(k)     = end_idxs[k] - start_idxs[k] + 1;
                dom_starts(k)   = start_idxs[k];
            }

            // fill Rk, the matrix of input points
            MatrixX<T> Rk(N.rows(), mfa_data.max_dim - mfa_data.min_dim + 1);           // one row for each input point
            VolIterator vol_iter(ndom_pts, dom_starts, input.ndom_pts());                 // iterator over input points
            VectorXi ijk(dom_dim);
            while (!vol_iter.done())
            {
                vol_iter.idx_ijk(vol_iter.cur_iter(), ijk);
                Rk.row(vol_iter.cur_iter()) = input.domain.block(vol_iter.ijk_idx(ijk), mfa_data.min_dim, 1, mfa_data.max_dim - mfa_data.min_dim + 1);
                vol_iter.incr_iter();
            }

            // compute the matrix R (one row for each control point)
            for (int i = 0; i < N.cols(); i++)
                for (int j = 0; j < R.cols(); j++)
                    // using array() for element-wise multiplication, which is what we want (not matrix mult.)
                    R(i, j) =
                        (N.col(i).array() *                 // ith basis functions for input pts
                         Rk.col(j).array()).sum();          // input points

            // debug
//             fmt::print(stderr, "Rk:\n{}\n", print_mat(Rk));
//             fmt::print(stderr, "R:\n{}\n", print_mat(R));
        }

        // Checks quantities needed for approximation
        void Quants(
                const VectorXi& nctrl_pts,      // number of control points
                VectorXi&       n,              // (output) number of control point spans in each dim
                VectorXi&       m)              // (output) number of input data point spans in each dim
        {
            if (mfa_data.p.size() != input.ndom_pts().size())
            {
                fmt::print(stderr, "ERROR: Encode() size of p must equal size of ndom_pts\n");
                fmt::print(stderr, "       p.size() = {}, ndom_pts.size() = {}\n", mfa_data.p.size(), input.ndom_pts().size());
                exit(1);
            }
            for (size_t i = 0; i < mfa_data.p.size(); i++)
            {
                if (nctrl_pts(i) <= mfa_data.p(i))
                {
                    fmt::print(stderr, "ERROR: Encode() number of control points in dimension {} must be at least p+1\n", i);
                    fmt::print(stderr, "       nctrl_pts[{}] = {}, p[{}] = {}\n", i, nctrl_pts(i), i, mfa_data.p(i));
                    exit(1);
                }
                if (nctrl_pts(i) > input.ndom_pts(i))
                {
                    fmt::print(stderr, "WARNING: Encode() number of control points exceeds number of input data points in dimension {}.\n", i);
                    fmt::print(stderr, "         nctrl_pts[{}] = {}, ndom_pts[{}] = {}", i, nctrl_pts(i), i, input.ndom_pts(i));
                }
            }

            n.resize(mfa_data.p.size());
            m.resize(mfa_data.p.size());
            for (size_t i = 0; i < mfa_data.p.size(); i++)
            {
                n(i)        =  nctrl_pts(i) - 1;
                m(i)        =  input.ndom_pts(i)  - 1;
            }
        }

        // solves for one curve of control points -- no weights (B-Spline encode only)
        // outputs go to specified control points and weights matrix and vector rather than default mfa
        void ctrlCurveBSpline(
            CurveIterator&          in_curve_iter,                  // current curve
            MatrixX<T>&             R,                              // right hand side, allocated by caller
            MatrixX<T>&             Q0,                             // first matrix of input points, allocated by caller
            MatrixX<T>&             Q1,                             // second matrix of input points, allocated by caller
            const MatrixX<T>&       Nt,                             // transpose of collocation matrix
            Eigen::LLT<MatrixX<T>>& llt,                            // LLT factorization of Nt*N
            MatrixX<T>&             P)                              // (output) control points
        {
            int dim = in_curve_iter.curve_dim();

            // copy one curve of input points to right hand side
            // add zero entries for rows that will correspond to deriv constraints
            while (!in_curve_iter.done())
            {
                int curve_idx = in_curve_iter.cur_iter();
                int vol_idx = in_curve_iter.cur_iter_full();    // point index. One for each grid point on this curve
                
                if (dim % 2 == 0)
                    R.row(curve_idx) = Q0.row(vol_idx);
                else
                    R.row(curve_idx) = Q1.row(vol_idx);
                
                in_curve_iter.incr_iter();
            }
            in_curve_iter.reset();

            P = llt.solve(Nt * R);
        }

        // solves for one curve of control points
        // outputs go to specified control points and weights matrix and vector rather than default mfa
        void CtrlCurve(
                const MatrixX<T>&   N,                  // basis functions for current dimension
                const MatrixX<T>&   NtN,                // Nt * N
                MatrixX<T>&         R,                  // (output) residual matrix for current dimension and curve
                MatrixX<T>&         P,                  // (output) solved points for current dimension and curve
                size_t              k,                  // current dimension
                size_t              co,                 // starting ofst for reading domain pts
                size_t              cs,                 // stride for reading domain points
                size_t              to,                 // starting ofst for writing control pts
                MatrixX<T>&         temp_ctrl0,         // first temporary control points buffer
                MatrixX<T>&         temp_ctrl1,         // second temporary control points buffer
                int                 curve_id,           // debugging
                MatrixX<T>&         ctrl_pts,           // (output) control points
                VectorX<T>&         weights,            // (output) weights
                bool                weighted = true)    // solve for and use weights
        {
            // solve for weights
            // TODO: avoid copying into Q by passing temp_ctrl0, temp_ctrl1, co, cs to Weights()
            // TODO: check that this is right, using co and cs for copying control points and domain points
            MatrixX<T> Q;
            Q.resize(input.ndom_pts(k), ctrl_pts.cols());
            if (k == 0)
            {
                for (auto i = 0; i < input.ndom_pts(k); i++)
                    Q.row(i) = input.domain.block(co + i * cs, mfa_data.min_dim, 1, mfa_data.max_dim - mfa_data.min_dim + 1);
            }
            else if (k % 2)
            {
                for (auto i = 0; i < input.ndom_pts(k); i++)
                    Q.row(i) = temp_ctrl0.row(co + i * cs);
            }
            else
            {
                for (auto i = 0; i < input.ndom_pts(k); i++)
                    Q.row(i) = temp_ctrl1.row(co + i * cs);
            }

            VectorX<T> temp_weights = VectorX<T>::Ones(N.cols());

#ifndef MFA_NO_WEIGHTS

            if (weighted)
                if (k == dom_dim - 1)                               // only during last dimension of separable iteration over dimensions
                    Weights(k, Q, N, NtN, curve_id, temp_weights);      // solve for weights

#endif

            // compute R
            // first dimension reads from domain
            // subsequent dims alternate reading temp_ctrl0 and temp_ctrl1
            // even dim reads temp_ctrl1, odd dim reads temp_ctrl0; opposite of writing order
            // because what was written in the previous dimension is read in the current one
            if (k == 0)
                RHS(k, N, R, temp_weights, co);                         // input points = default domain
            else if (k % 2)
                RHS(k, temp_ctrl0, N, R, temp_weights, co, cs);         // input points = temp_ctrl0
            else
                RHS(k, temp_ctrl1, N, R, temp_weights, co, cs);         // input points = temp_ctrl1

            // rationalize NtN, ie, weigh the basis function coefficients
            MatrixX<T> NtN_rat = NtN;
            mfa_data.Rationalize(k, temp_weights, N, NtN_rat);

            // solve for P
#ifdef WEIGH_ALL_DIMS                                   // weigh all dimensions
            P = NtN_rat.ldlt().solve(R);
#else                                                   // don't weigh domain coordinate (only range)
            // TODO: avoid 2 solves?
            MatrixX<T> P2(P.rows(), P.cols());
            P = NtN.ldlt().solve(R);                            // nonrational domain coordinates
            P2 = NtN_rat.ldlt().solve(R);                       // rational range coordinate
            for (auto i = 0; i < P.rows(); i++)
                P(i, P.cols() - 1) = P2(i, P.cols() - 1);
#endif

            // append points from P to control points that will become inputs for next dimension
            // TODO: any way to avoid this?
            CopyCtrl(P, k, co, cs, to, ctrl_pts, temp_ctrl0, temp_ctrl1);

            // copy weights of final dimension to mfa
            if (k == dom_dim - 1)
            {
                for (auto i = 0; i < temp_weights.size(); i++)
                    weights(to + i * cs) = temp_weights(i);
            }
        }

        // Copy individual curve of control points to intermediate volumes
        // For use with dimension-separable encode
        void copyCtrl(
            CurveIterator&          outputCurveIter,                // curve in output volume
            const MatrixX<T>&       P,                              // control points to copy
            MatrixX<T>&             Q0,                             // first matrix of output points
            MatrixX<T>&             Q1)                             // second matrix of output points
        {
            MatrixX<T>& output = outputCurveIter.curve_dim() % 2 == 0 ? Q1 : Q0;
            while (!outputCurveIter.done())
            {
                // Copy control point in P to corresponding output row
                output.row(outputCurveIter.cur_iter_full()) = P.row(outputCurveIter.cur_iter());
                
                // Move along the curve
                outputCurveIter.incr_iter();
            }
        }

        // append solved control points from P to become inputs for next dimension
        // TODO: any way to avoid this copy?
        // last dimension gets copied to final control points
        // This version specifies a location for ctrl_pts rather than default one in mfa
        // previous dimensions get copied to alternating double buffers
        void CopyCtrl(
                const MatrixX<T>&   P,              // solved points for current dimension and curve
                int                 k,              // current dimension
                size_t              co,             // starting offset for reading domain points
                size_t              cs,             // stride for reading domain points
                size_t              to,             // starting offset for writing control points
                MatrixX<T>&         ctrl_pts,       // (output) control points
                MatrixX<T>&         temp_ctrl0,     // (output) first temporary control points buffer
                MatrixX<T>&         temp_ctrl1)     // (output) second temporary control points buffer
        {
            int ndims = dom_dim;

            // if there is only one dim, copy straight to output
            if (ndims == 1)
            {
                for (int i = 0; i < P.rows(); i++)
                    ctrl_pts.row(to + i * cs) = P.row(i);
            }
            // first dim copied from domain to temp_ctrl0
            else if (k == 0)
            {
                for (int i = 0; i < P.rows(); i++)
                    temp_ctrl0.row(to + i * cs) = P.row(i);
            }
            // even numbered dims (but not the last one) copied from P to temp_ctrl0
            else if (k % 2 == 0 && k < ndims - 1)
            {
                for (int i = 0; i < P.rows(); i++)
                    temp_ctrl0.row(to + i * cs) = P.row(i);
            }
            // odd numbered dims (but not the last one) copied from P to temp_ctrl1
            else if (k % 2 == 1 && k < ndims - 1)
            {
                for (int i = 0; i < P.rows(); i++)
                    temp_ctrl1.row(to + i * cs) = P.row(i);
            }
            // final dim if even is copied from temp_ctrl1 to ctrl_pts
            else if (k == ndims - 1 && k % 2 == 0)
            {
                for (int i = 0; i < P.rows(); i++)
                    ctrl_pts.row(to + i * cs) = P.row(i);
            }
            // final dim if odd is copied from temp_ctrl0 to ctrl_pts
            else if (k == ndims - 1 && k % 2 == 1)
            {
                for (int i = 0; i < P.rows(); i++)
                    ctrl_pts.row(to + i * cs) = P.row(i);
            }
        }

        // append solved control points from P to become inputs for next dimension
        // TODO: any way to avoid this copy?
        // last dimension gets copied to final control points
        // previous dimensions get copied to alternating double buffers
        void CopyCtrl(
                const MatrixX<T>&   P,              // solved points for current dimension and curve
                int                 k,              // current dimension
                size_t              co,             // starting offset for reading domain points
                size_t              cs,             // stride for reading domain points
                size_t              to,             // starting offset for writing control points
                TensorProduct<T>&   tensor,         // (output) tensor product containing result
                MatrixX<T>&         temp_ctrl0,     // first temporary control points buffer
                MatrixX<T>&         temp_ctrl1)     // second temporary control points buffer
        {
            int ndims = dom_dim;

            // if there is only one dim, copy straight to output
            if (ndims == 1)
            {
                for (int i = 0; i < P.rows(); i++)
                    tensor.ctrl_pts.row(to + i * cs) = P.row(i);
            }
            // first dim copied from domain to temp_ctrl0
            else if (k == 0)
            {
                for (int i = 0; i < P.rows(); i++)
                    temp_ctrl0.row(to + i * cs) = P.row(i);
            }
            // even numbered dims (but not the last one) copied from P to temp_ctrl0
            else if (k % 2 == 0 && k < ndims - 1)
            {
                for (int i = 0; i < P.rows(); i++)
                    temp_ctrl0.row(to + i * cs) = P.row(i);
            }
            // odd numbered dims (but not the last one) copied from P to temp_ctrl1
            else if (k % 2 == 1 && k < ndims - 1)
            {
                for (int i = 0; i < P.rows(); i++)
                    temp_ctrl1.row(to + i * cs) = P.row(i);
            }
            // final dim if even is copied from temp_ctrl1 to ctrl_pts
            else if (k == ndims - 1 && k % 2 == 0)
            {
                for (int i = 0; i < P.rows(); i++)
                    tensor.ctrl_pts.row(to + i * cs) = P.row(i);
            }
            // final dim if odd is copied from temp_ctrl0 to ctrl_pts
            else if (k == ndims - 1 && k % 2 == 1)
            {
                for (int i = 0; i < P.rows(); i++)
                    tensor.ctrl_pts.row(to + i * cs) = P.row(i);
            }
        }

        // computes new knots to be inserted into a curve
        // for each current knot span where the error is greater than the limit, finds the domain point
        // where the error is greatest and adds the knot at that parameter value
        //
        // this version takes a set of control points as input instead of mfa_data.ctrl_pts
        int ErrorCurve(
                size_t                  k,          // current dimension
                const TensorProduct<T>& tensor,     // current tensor product
                size_t                  co,         // starting ofst for reading domain pts
                const MatrixX<T>&       ctrl_pts,   // control points
                const VectorX<T>&       weights,    // weights associated with control points
                VectorX<T>              extents,    // extents in each dimension, for normalizing error (size 0 means do not normalize)
                set<int>&               err_spans,  // (output) spans with error greater than err_limit
                T                       err_limit)  // max allowable error
        {
            mfa::Decoder<T> decoder(mfa_data, verbose);
            int pt_dim = tensor.ctrl_pts.cols();            // control point dimensonality
            VectorX<T> cpt(pt_dim);                         // decoded curve point
            int nerr = 0;                                   // number of points with error greater than err_limit
            int span = mfa_data.p[k];                            // current knot span of the domain point being checked
            if (!extents.size())
                extents = VectorX<T>::Ones(input.domain.cols());

            for (auto i = 0; i < input.ndom_pts(k); i++)      // all domain points in the curve
            {
                while (mfa_data.tmesh.all_knots[k][span + 1] < 1.0 && mfa_data.tmesh.all_knots[k][span + 1] <= input.params->param_grid[k][i])
                    span++;

                decoder.CurvePt(k, input.params->param_grid[k][i], ctrl_pts, weights, tensor, cpt);


                // error
                T max_err = 0.0;
                for (auto j = 0; j < mfa_data.max_dim - mfa_data.min_dim + 1; j++)
                {
                    T err = fabs(cpt(j) - input.domain(co + i * input.g.ds[k], mfa_data.min_dim + j)) / extents(mfa_data.min_dim + j);
                    max_err = err > max_err ? err : max_err;
                }

                if (max_err > err_limit &&
                        // don't allow more control points than input points
                        mfa_data.tmesh.tensor_prods.size() == 1 &&
                        tensor.nctrl_pts(k) + err_spans.size() <= input.ndom_pts(k))
                {
                    // debug
//                     fmt::print(stderr, "ErrorCurve(): 1: dim {} i {} max_err {}\n", k, i, max_err);

                    // don't duplicate spans
                    set<int>::iterator it = err_spans.find(span);
                    if (!err_spans.size() || it == err_spans.end())
                    {
                        // ensure there would be a domain point in both halves of the span if it were split
                        bool split_left = false;
                        for (auto j = i; input.params->param_grid[k][j] >= mfa_data.tmesh.all_knots[k][span]; j--)
                            if (input.params->param_grid[k][j] < (mfa_data.tmesh.all_knots[k][span] + mfa_data.tmesh.all_knots[k][span + 1]) / 2.0)
                            {
                                split_left = true;
                                break;
                            }
                        bool split_right = false;
                        for (auto j = i; input.params->param_grid[k][j] < mfa_data.tmesh.all_knots[k][span + 1]; j++)
                            if (input.params->param_grid[k][j] >= (mfa_data.tmesh.all_knots[k][span] + mfa_data.tmesh.all_knots[k][span + 1]) / 2.0)
                            {
                                split_right = true;
                                break;
                            }
                        // mark the span and count the point if the span can (later) be split
                        if (split_left && split_right)
                            err_spans.insert(it, span);
                    }
                    // count the point in the total even if the span is not marked for splitting
                    // total used to find worst curve, defined as the curve with the most domain points in
                    // error (including multiple domain points per span and points in spans that can't be
                    // split further)
                    nerr++;
                }
            }

            return nerr;
        }

#if defined(MFA_TMESH)

        // refines a T-mesh at a given parent level
        // returns true no change in knots; all tensors at the parent level are done
        bool Refine(
                int                         parent_level,                       // level of parent tensors to refine
                int                         child_level,                        // level of children to create
                T                           err_limit,                          // max allowable error
                const VectorX<T>&           extents,                            // extents in each dimension, for normalizing error (size 0 means do not normalize)
                int                         pad,                                // padding (per side) for all tensors
                int                         edge_pad,                           // extra padding (per side) for tensor at the global edge
                vector<TensorProduct<T>>&   new_tensors)                        // (output) new tensors scheduled to be added
        {
            // typing shortcuts
            Tmesh<T>&                   tmesh                   = mfa_data.tmesh;
            vector<vector<T>>&          all_knots               = tmesh.all_knots;
            vector<vector<int>>&        all_knot_levels         = tmesh.all_knot_levels;
            vector<vector<ParamIdx>>&   all_knot_param_idxs     = tmesh.all_knot_param_idxs;
            vector<TensorProduct<T>>&   tensor_prods            = tmesh.tensor_prods;
            VectorXi&                   p                       = mfa_data.p;

            vector<vector<KnotIdx>>     inserted_knot_idxs(dom_dim);            // indices in each dim. of inserted knots in full knot vector after insertion
            vector<vector<T>>           inserted_knots(dom_dim);                // knots to be inserted in each dim.
            vector<TensorIdx>           parent_tensor_idxs;                     // tensors having knots inserted

            VectorX<T> myextents = extents.size() ? extents : VectorX<T>::Ones(tensor_prods[0].ctrl_pts.cols());
            ErrorStats<T> error_stats;

            // find new knots
            mfa::NewKnots<T> nk(mfa_data, input);

            // vectors of new_nctrl_pts, new_ctrl_pts, new_weights, one instance for each knot to be inserted
            vector<VectorXi>    new_nctrl_pts;
            vector<MatrixX<T>>  new_ctrl_pts;
            vector<VectorX<T>>  new_weights;

            // timing
            double error_spans_time = MPI_Wtime();

            // check all knots spans for error
            bool done = nk.AllErrorSpans(
                    parent_level,
                    myextents,
                    err_limit,
                    false,
                    new_tensors,
                    parent_tensor_idxs,
                    inserted_knot_idxs,
                    inserted_knots,
                    error_stats);

            // debug
//             fmt::print(stderr, "Refine(): parent_level {} child_level {} n_insertions {} done {}\n",
//                     parent_level, child_level, parent_tensor_idxs.size(), done);

            if (done)                                                           // nothing inserted
                return true;

            int n_insertions = parent_tensor_idxs.size();                       // number of knots to insert
            for (auto j = 0; j < dom_dim; j++)
                assert(inserted_knot_idxs[j].size() == n_insertions &&
                        inserted_knots[j].size() == n_insertions);

            vector<bool> inserted(dom_dim);                                     // whether the current insertion succeeded (in each dim)

            // timing
            error_spans_time    = MPI_Wtime() - error_spans_time;
            double insert_time  = MPI_Wtime();

            // debug
//             fmt::print(stderr, "n_insertions {}\n", n_insertions);

            for (auto i = 0; i < n_insertions; i++)                             // for all knots to be inserted
            {
                // debug: check that parent tensor level matches refinement level
                // TODO: remove after code works
                if (tensor_prods[parent_tensor_idxs[i]].level > parent_level)
                    throw MFAError(fmt::format("Error: Refine(): insertion index {} with parent tensor idx {} "
                            "at level {}, but parent_level is {}. This should not happen.\n",
                            i, parent_tensor_idxs[i], tensor_prods[parent_tensor_idxs[i]].level, parent_level));

                // debug
//                 fmt::print(stderr, "inserted_knot_idxs[{}] = [{}, {}]\n", i, inserted_knot_idxs[0][i], inserted_knot_idxs[1][i]);

                // insert the new knot into tmesh all_knots
                // NB: insert_knot adjusts knot_mins, maxs of existing tensors, meaning
                // no further adjustment to existing tensors should be done here
                int retval;
                bool new_candidate = false;                                     // make new candidate tensor for this knot
                for (auto j = 0; j < dom_dim; j++)
                {
                    inserted[j] = false;
                    retval = tmesh.insert_knot(
                                j,
                                child_level,
                                inserted_knots[j][i],
                                input.params->param_grid,
                                inserted_knot_idxs[j][i]);

                    if (retval == 1 || retval == 2)
                    {
                        inserted[j] = true;
                        new_candidate = true;
                    }
                }

                // it's possible that all components of the knot exist separately but not together
                // in this case check if the full-dimension knot is already part of a candidate tensor before skipping
                if (find(inserted.begin(), inserted.end(), true) == inserted.end())     // knot exists in all dimensions separately
                {
                    vector<KnotIdx> knot(dom_dim);                                      // full-dim. knot
                    for (auto j = 0; j < dom_dim; j++)
                        knot[j] = inserted_knot_idxs[j][i];

                    TensorIdx k;
                    for (k = 0; k < new_tensors.size(); k++)                            // check all candidate tensors
                    {
                        auto& c = new_tensors[k];
                        if (tmesh.in(knot, c.knot_mins, c.knot_maxs))
                            break;
                    }
                    if (k == new_tensors.size())                                        // no candidates contain the knot
                            new_candidate = true;
                }

                if (!new_candidate)
                    continue;

                // make a candidate tensor with the new knot plus the pad
                TensorProduct<T> c(dom_dim);
                c.level                 = child_level;
                c.parent                = parent_tensor_idxs[i];
                c.parent_exists         = true;
                TensorProduct<T>& pt    = tensor_prods[parent_tensor_idxs[i]];             // parent tensor of the candidate tensor
                std::vector<KnotIdx> inserted_knot_idx(dom_dim);
                for (auto j = 0; j < dom_dim; j++)
                    inserted_knot_idx[j] = inserted_knot_idxs[j][i];
                tmesh.make_candidate(inserted_knot_idx, c, pt, pad, edge_pad);

                // adjust knot mins, maxs of tensors to be added so far because of inserted knots
                for (auto tidx = 0; tidx < new_tensors.size(); tidx++)          // for all tensors scheduled to be added so far
                {
                    auto& t = new_tensors[tidx];

                    // adjust previously scheduled tensor knot mins, maxs for new knot insertion
                    for (auto j = 0; j < dom_dim; j++)
                    {
                        if (inserted[j] && inserted_knot_idxs[j][i] <= t.knot_mins[j])
                            t.knot_mins[j]++;
                        if (inserted[j] && inserted_knot_idxs[j][i] <= t.knot_maxs[j])
                            t.knot_maxs[j]++;
                    }
                }

                // debug: check knot mins and maxs of candidate that they don't exceed some level (eg., parent)
                // TODO: remove once stable
                if (!tmesh.check_knot_edge_level(c, tensor_prods[c.parent].level))
                    throw MFAError(fmt::format("Refine() 1: knot mins/maxs exceed parent level\n"));

                // check/adjust candidate knot mins and maxs subset and intersection against tensors to be added so far
                while (1)
                {
                    bool changed_new_tensors = false;                               // new_tensors changed and will need to be (re)checked
                    bool add    = true;                                             // the candidate tensor c should be added to the new tensors

                    for (auto tidx = 0; tidx < new_tensors.size(); tidx++)          // for all tensors scheduled to be added so far
                    {
                        auto& t = new_tensors[tidx];
                        if (t.level < 0)                                            // t was marked as invalid and should be skipped
                            continue;

                        // candidate c is a subset of an already scheduled tensor t
                        // keep t, invalidate c
                        if (tmesh.subset(c.knot_mins, c.knot_maxs, t.knot_mins, t.knot_maxs))
                        {
                            t.level             = child_level;
                            add                 = false;
                            break;
                        }

                        // an already scheduled tensor is a subset of the candidate
                        // keep c, invalidate t
                        else if (tmesh.subset(t.knot_mins, t.knot_maxs, c.knot_mins, c.knot_maxs))
                        {
                            if (t.parent != c.parent)
                            {
                                // TODO: not sure if this should be an error, or if the parent should be reset
                                fmt::print(stderr, "Error: already scheduled tensor is a subset of the candidate tensor, but they have different parents. This should not happen\n");
                                abort();
                                //                         t.parent    = c.parent;
                            }
                            t.level             = -1;
                            add                 = true;
                            changed_new_tensors = true;
                        }

                        // candidate intersects an already scheduled tensor, to within some proximity
                        // merge c into t, update and keep t, invalidate c
                        // pad - 1 allows remainders of size pad, which is what we want
                        else if (tmesh.intersect(c, t, pad - 1))
                        {
                            if (c.parent == t.parent)                           // only merge tensors refined from the same parent
                            {
                                tmesh.merge_tensors(t, c, pad, edge_pad);       // merge c into t, updating the knot mins, maxs of t
                                t.level             = child_level;
                                add                 = false;
                                // debug
//                                 fmt::print(stderr, "Refine(): merging tensors\n");
                                break;
                            }
                        }

                    }       // for all tensors scheduled to be added so far

                    // schedule the tensor to be added
                    if (add)
                    {
                        new_tensors.push_back(c);

                        // debug: check knot mins and maxs of candidate that they don't exceed some level (eg., parent)
                        // TODO: remove once stable
                        if (!tmesh.check_knot_edge_level(c, tensor_prods[c.parent].level))
                            throw MFAError(fmt::format("Refine() 2: knot mins/maxs exceed parent level\n"));
                    }

                    if (!changed_new_tensors)
                        break;
                }   // while !all_done
            }   // for all knots to be inserted

            // timing
//             fmt::print(stderr, "error spans time:       {:.3e} s.\n", error_spans_time);

            return false;
        }

#elif defined(MFA_OVERLAYS)

        // refines a T-mesh at a given parent level
        // returns true no change in knots; all tensors at the parent level are done
        bool Refine(
                int                         parent_level,                       // level of parent tensors to refine
                int                         child_level,                        // level of children to create
                T                           err_limit,                          // max allowable error
                const VectorX<T>&           extents,                            // extents in each dimension, for normalizing error (size 0 means do not normalize)
                int                         pad,                                // padding (per side) for all tensors
                int                         edge_pad,                           // extra padding (per side) for tensor at the global edge
                vector<TensorProduct<T>>&   new_tensors)                        // (output) new tensors scheduled to be added
        {
            // typing shortcuts
            Tmesh<T>&                   tmesh                   = mfa_data.tmesh;
            vector<vector<T>>&          all_knots               = tmesh.all_knots;
            vector<vector<int>>&        all_knot_levels         = tmesh.all_knot_levels;
            vector<vector<ParamIdx>>&   all_knot_param_idxs     = tmesh.all_knot_param_idxs;
            vector<TensorProduct<T>>&   tensor_prods            = tmesh.tensor_prods;
            VectorXi&                   p                       = mfa_data.p;

            vector<vector<KnotIdx>>     inserted_knot_idxs(dom_dim);            // indices in each dim. of inserted knots in full knot vector after insertion
            vector<vector<T>>           inserted_knots(dom_dim);                // knots to be inserted in each dim.
            vector<TensorIdx>           parent_tensor_idxs;                     // tensors having knots inserted

            VectorX<T> myextents = extents.size() ? extents : VectorX<T>::Ones(tensor_prods[0].ctrl_pts.cols());
            ErrorStats<T> error_stats;

            // find new knots
            mfa::NewKnots<T> nk(mfa_data, input);

            // vectors of new_nctrl_pts, new_ctrl_pts, new_weights, one instance for each knot to be inserted
            vector<VectorXi>    new_nctrl_pts;
            vector<MatrixX<T>>  new_ctrl_pts;
            vector<VectorX<T>>  new_weights;

            // timing
            double error_spans_time = MPI_Wtime();

            // check all knots spans for error
            bool done = nk.AllErrorSpans(
                    parent_level,
                    myextents,
                    err_limit,
                    false,
                    new_tensors,
                    parent_tensor_idxs,
                    inserted_knot_idxs,
                    inserted_knots,
                    error_stats);

            if (done)                                                           // nothing inserted
                return true;

            int n_insertions = parent_tensor_idxs.size();                       // number of knots to insert
            for (auto j = 0; j < dom_dim; j++)
                assert(inserted_knot_idxs[j].size() == n_insertions &&
                        inserted_knots[j].size() == n_insertions);

            vector<bool> inserted(dom_dim);                                     // whether the current insertion succeeded (in each dim)

            // timing
            error_spans_time    = MPI_Wtime() - error_spans_time;
            double insert_time  = MPI_Wtime();

            for (auto i = 0; i < n_insertions; i++)                             // for all knots to be inserted
            {
                // debug: check that parent tensor level matches refinement level
                // TODO: remove after code works
                if (tensor_prods[parent_tensor_idxs[i]].level > parent_level)
                    throw MFAError(fmt::format("Error: Refine(): insertion index {} with parent tensor idx {} "
                            "at level {}, but parent_level is {}. This should not happen.\n",
                            i, parent_tensor_idxs[i], tensor_prods[parent_tensor_idxs[i]].level, parent_level));

                // insert the new knot into tmesh all_knots
                // NB: insert_knot adjusts knot_mins, maxs of existing tensors, meaning
                // no further adjustment to existing tensors should be done here
                int retval;
                bool new_candidate = false;                                     // make new candidate tensor for this knot
                for (auto j = 0; j < dom_dim; j++)
                {
                    inserted[j] = false;
                    retval = tmesh.insert_knot(
                                j,
                                child_level,
                                inserted_knots[j][i],
                                input.params->param_grid,
                                inserted_knot_idxs[j][i]);

                    if (retval == 1 || retval == 2)
                    {
                        inserted[j] = true;
                        new_candidate = true;
                    }
                }

                // it's possible that all components of the knot exist separately but not together
                // in this case check if the full-dimension knot is already part of a candidate tensor before skipping
                if (find(inserted.begin(), inserted.end(), true) == inserted.end())     // knot exists in all dimensions separately
                {
                    vector<KnotIdx> knot(dom_dim);                                      // full-dim. knot
                    for (auto j = 0; j < dom_dim; j++)
                        knot[j] = inserted_knot_idxs[j][i];

                    TensorIdx k;
                    for (k = 0; k < new_tensors.size(); k++)                            // check all candidate tensors
                    {
                        auto& c = new_tensors[k];
                        if (tmesh.in(knot, c.knot_mins, c.knot_maxs))
                            break;
                    }
                    if (k == new_tensors.size())                                        // no candidates contain the knot
                            new_candidate = true;
                }

                if (!new_candidate)
                    continue;

                // make a candidate tensor with the new knot plus the pad
                TensorProduct<T> c(dom_dim);
                c.level                 = child_level;
                c.parent                = parent_tensor_idxs[i];
                c.parent_exists         = true;
                TensorProduct<T>& pt    = tensor_prods[parent_tensor_idxs[i]];             // parent tensor of the candidate tensor
                std::vector<KnotIdx> inserted_knot_idx(dom_dim);
                for (auto j = 0; j < dom_dim; j++)
                    inserted_knot_idx[j] = inserted_knot_idxs[j][i];
                tmesh.make_candidate(inserted_knot_idx, c, pt, pad, edge_pad);

                // adjust knot mins, maxs of tensors to be added so far because of inserted knots
                for (auto tidx = 0; tidx < new_tensors.size(); tidx++)              // for all tensors scheduled to be added so far
                {
                    auto& t = new_tensors[tidx];

                    // adjust previously scheduled tensor knot mins, maxs for new knot insertion
                    for (auto j = 0; j < dom_dim; j++)
                    {
                        if (inserted[j] && inserted_knot_idxs[j][i] <= t.knot_mins[j])
                            t.knot_mins[j]++;
                        if (inserted[j] && inserted_knot_idxs[j][i] <= t.knot_maxs[j])
                            t.knot_maxs[j]++;
                    }
                }

                // debug: check knot mins and maxs of candidate that they don't exceed some level (eg., parent)
                // TODO: remove once stable
                if (!tmesh.check_knot_edge_level(c, tensor_prods[c.parent].level))
                    throw MFAError(fmt::format("Refine(): knot mins/maxs exceed parent level\n"));

                // check/adjust candidate knot mins and maxs subset and intersection against tensors to be added so far
                while (1)
                {
                    bool changed_new_tensors = false;                               // new_tensors changed and will need to be (re)checked
                    bool add    = true;                                             // the candidate tensor c should be added to the new tensors

                    for (auto tidx = 0; tidx < new_tensors.size(); tidx++)          // for all tensors scheduled to be added so far
                    {
                        auto& t = new_tensors[tidx];
                        if (t.level < 0)                                            // t was marked as invalid and should be skipped
                            continue;

                        // candidate c is a subset of an already scheduled tensor t
                        // keep t, invalidate c
                        if (tmesh.subset(c.knot_mins, c.knot_maxs, t.knot_mins, t.knot_maxs))
                        {
                            t.level             = child_level;
                            add                 = false;
                            break;
                        }

                        // an already scheduled tensor is a subset of the candidate
                        // keep c, invalidate t
                        else if (tmesh.subset(t.knot_mins, t.knot_maxs, c.knot_mins, c.knot_maxs))
                        {
                            if (t.parent != c.parent)
                            {
                                // TODO: not sure if this should be an error, or if the parent should be reset
                                throw MFAError(fmt::format("Refine()Error: already scheduled tensor is a subset of the candidate tensor, but they have different parents."));
                                //                         t.parent    = c.parent;
                            }
                            t.level             = -1;
                            add                 = true;
                            changed_new_tensors = true;
                        }

                        // candidate intersects an already scheduled tensor, to within some proximity
                        // merge c into t, update and keep t, invalidate c
                        // pad - 1 allows remainders of size pad, which is what we want
                        else if (tmesh.intersect(c, t, pad - 1))
                        {
                            if (c.parent == t.parent)                           // only merge tensors refined from the same parent
                            {
                                tmesh.merge_tensors(t, c, -1, 0);       // merge c into t, updating the knot mins, maxs of t
                                t.level             = child_level;
                                add                 = false;
                                break;
                            }
                        }

                    }       // for all tensors scheduled to be added so far

                    // schedule the tensor to be added
                    if (add)
                    {
                        new_tensors.push_back(c);

                        // debug: check knot mins and maxs of candidate that they don't exceed some level (eg., parent)
                        // TODO: remove once stable
                        if (!tmesh.check_knot_edge_level(c, tensor_prods[c.parent].level))
                            throw MFAError(fmt::format("Refine() 2: knot mins/maxs exceed parent level\n"));
                    }

                    if (!changed_new_tensors)
                        break;
                }   // while !all_done
            }   // for all knots to be inserted

            // knot insertion shifted global knot indices; rebuild the knot->tensor hash maps so that lookups
            // (used by lookup_tensor() in the decoder ownership test, knot_intersections(), next_inter_dim()) are valid when decoding before new tensors are appended
            tmesh.hash_all_tensors();
            tmesh.hash_all_tensors_dim();

            // timing
//             fmt::print(stderr, "error spans time:       {:.3e} s.\n", error_spans_time);

            return false;
        }

#endif

#if defined(MFA_TMESH)

        // final double-check that new tensor products do not intersect each other within some pad amount
        // check all tensors to be added against each other
        void CheckNewTensors(
                vector<TensorProduct<T>>&   new_tensors,                        // new tensors scheduled to be added
                int                         pad,                                // padding for all tensors
                int                         edge_pad)                           // extra padding for tensor at the global edge
        {
            Tmesh<T>& tmesh = mfa_data.tmesh;
            VectorXi& p     = mfa_data.p;

            while (1)
            {
                bool changed_new_tensors = false;                               // new_tensors changed and will need to be (re)checked

                for (auto cidx = 0; cidx < new_tensors.size(); cidx++)          // for all candidate tensors from tensors scheduled to be added so far
                {
                    auto& c = new_tensors[cidx];
                    if (c.level < 0)                                            // c was marked as invalid and should be skipped
                        continue;

                    for (auto tidx = 0; tidx < new_tensors.size(); tidx++)      // for all tensors scheduled to be added so far
                    {
                        auto& t = new_tensors[tidx];
                        if (cidx == tidx || t.level < 0)                        // t was marked as invalid and should be skipped
                            continue;

                        // candidate c is a subset of an already scheduled tensor t
                        // keep t, invalidate c
                        if (tmesh.subset(c.knot_mins, c.knot_maxs, t.knot_mins, t.knot_maxs))
                        {
                            c.level             = -1;
                            break;
                        }

                        // an already scheduled tensor is a subset of the candidate
                        // keep c, invalidate t
                        else if (tmesh.subset(t.knot_mins, t.knot_maxs, c.knot_mins, c.knot_maxs))
                        {
                            if (t.parent != c.parent)
                            {
                                // TODO: not sure if this should be an error, or if the parent should be reset
                                fmt::print(stderr, "Error: already scheduled tensor is a subset of the candidate tensor, but they have different parents. This should not happen\n");
                                abort();
                                //                         t.parent    = c.parent;
                            }
                            t.level             = -1;
                        }

                        // candidate intersects an already scheduled tensor, to within some proximity
                        // merge c into to t, update and keep t, invalidate c
                        // pad - 1 allows remainders of size pad, which is what we want
                        else if (tmesh.intersect(c, t, pad - 1))
                        {
                            if (c.parent == t.parent)                           // only merge tensors refined from the same parent
                            {
                                tmesh.merge_tensors(t, c, pad, edge_pad);       // merge c into t, updating the knot mins, maxs of t
                                c.level                 = -1;
                                changed_new_tensors     = true;
                                break;
                            }
                        }

                    }   // for all tensors tidx
                }   // for all tensors cidx

                if (!changed_new_tensors)
                    break;
            }   // while !all_done
        }

#elif defined(MFA_OVERLAYS)

        // final double-check that new tensor products do not intersect each other within some pad amount
        // check all tensors to be added against each other
        void CheckNewTensors(
                vector<TensorProduct<T>>&   new_tensors,                        // new tensors scheduled to be added
                int                         pad,                                // padding for all tensors
                int                         edge_pad)                           // extra padding for tensor at the global edge
        {
            Tmesh<T>& tmesh = mfa_data.tmesh;
            VectorXi& p     = mfa_data.p;

            while (1)
            {
                bool changed_new_tensors = false;                               // new_tensors changed and will need to be (re)checked

                for (auto cidx = 0; cidx < new_tensors.size(); cidx++)          // for all candidate tensors from tensors scheduled to be added so far
                {
                    auto& c = new_tensors[cidx];
                    if (c.level < 0)                                            // c was marked as invalid and should be skipped
                        continue;

                    for (auto tidx = 0; tidx < new_tensors.size(); tidx++)      // for all tensors scheduled to be added so far
                    {
                        auto& t = new_tensors[tidx];
                        if (cidx == tidx || t.level < 0)                        // t was marked as invalid and should be skipped
                            continue;

                        // candidate c is a subset of an already scheduled tensor t
                        // keep t, invalidate c
                        if (tmesh.subset(c.knot_mins, c.knot_maxs, t.knot_mins, t.knot_maxs))
                        {
                            c.level             = -1;
                            break;
                        }

                        // an already scheduled tensor is a subset of the candidate
                        // keep c, invalidate t
                        else if (tmesh.subset(t.knot_mins, t.knot_maxs, c.knot_mins, c.knot_maxs))
                        {
                            if (t.parent != c.parent)
                            {
                                // TODO: not sure if this should be an error, or if the parent should be reset
                                throw MFAError(fmt::format("CheckNewTensors: already scheduled tensor is a subset of the candidate tensor, but they have different parents."));
                                //                         t.parent    = c.parent;
                            }
                            t.level             = -1;
                        }

                        // candidate intersects an already scheduled tensor, to within some proximity
                        // merge c into to t, update and keep t, invalidate c
                        // pad - 1 allows remainders of size pad, which is what we want
                        else if (tmesh.intersect(c, t, pad - 1))
                        {
                            if (c.parent == t.parent)                           // only merge tensors refined from the same parent
                            {
                                tmesh.merge_tensors(t, c, -1, 0);       // merge c into t, updating the knot mins, maxs of t
                                c.level                 = -1;
                                changed_new_tensors     = true;
                                break;
                            }
                        }

                    }   // for all tensors tidx
                }   // for all tensors cidx

                if (!changed_new_tensors)
                    break;
            }   // while !all_done
        }

#endif

#if defined MFA_TMESH

        // appends and encodes a vector of new tensor products
        // returns whether all tensors were successfully added
        bool AddNewTensors(
                vector<TensorProduct<T>>& new_tensors,
                int pad)                                        // required distance between new tensors and existing tensors
        {
            // typing shortcuts
            auto&   tmesh                   = mfa_data.tmesh;
            auto&   tensor_prods            = tmesh.tensor_prods;
            auto&   p                       = mfa_data.p;

            bool retval = true;

            for (auto k = 0; k < new_tensors.size(); k++)       // for all tensors to append
            {
                auto& t = new_tensors[k];

                if (t.level < 0)                                // tensor was removed from the schedule
                    continue;

                // check one last time intersection of new tensor t and other existing tensors e in new_tensors would result in too small of a tensor
                for (auto j = 0; j < tensor_prods.size(); j++)
                {
                    auto& e = tensor_prods[j];                  // existing tensor

                    // outright intersection that is too near to edge of existing tensor
                    // can't handle this case at this point in the algorithm
                    // need to invalidate the candidate, mark intersected existing tensor as not done
                    // check its level, hopefully no higher up than the parent level
                    // and don't increase the parent level
                    // wait to pick this candidate up in the next iteration

                    // check for intersection between t (tensor to be added) and e (existing tensor)
                    std::vector<KnotIdx> inter_mins(t.knot_mins.size());
                    std::vector<KnotIdx> inter_maxs(t.knot_maxs.size());
                    if (tmesh.intersects(t.knot_mins, t.knot_maxs, e.knot_mins, e.knot_maxs, inter_mins, inter_maxs))
                    {
                        // check intersection amount in each dimension
                        // since the candidate is the deepest level, consider all knot indices using a simple subtraction (not Tmesh::knot_idx_dist()
                        bool found_inter = false;
                        for (auto i = 0; i < dom_dim; i++)
                        {
                            // check t.knot_mins against both sides of e
                            if (t.level > 0 && t.knot_mins[i] > e.knot_mins[i] && t.knot_mins[i] < e.knot_maxs[i])
                            {
                                if (t.knot_mins[i] - e.knot_mins[i] < pad || e.knot_maxs[i] - t.knot_mins[i] < pad)
                                {
                                    found_inter = true;
                                    break;
                                }
                            }
                            // check t.knot_maxs against both sides of e
                            if (t.level > 0 && !found_inter && t.knot_maxs[i] > e.knot_mins[i] && t.knot_maxs[i] < e.knot_maxs[i])
                            {
                                if (t.knot_maxs[i] - e.knot_mins[i] < pad || e.knot_maxs[i] - t.knot_maxs[i] < pad)
                                {
                                    found_inter = true;
                                    break;
                                }
                            }
                        }

                        if (found_inter)
                        {
                            // debug
                            fmt::print(stderr, "\nAddNewTensors(): t: knot_mins [{}] knot_maxs [{}] level {} intersects existing tensor e: knot_mins [{}] knot_maxs [{}] level {} with small distance\n",
                                    fmt::join(t.knot_mins, ","), fmt::join(t.knot_maxs, ","), t.level, fmt::join(e.knot_mins, ","), fmt::join(e.knot_maxs, ","), e.level);

                            // invalidate this tensor
                            t.level = -1;
                            retval  = false;
                        }

                        if (t.level < 0)
                            e.done = false;                 // any existing tensor intersecting a tensor that could not be added should be rechecked next time
                    }       // e intersects t

                    // check for nearness to existing tensor without actually intersecting
                    // in this case, merge e and t, enlarging to cover e
                    // pad - 1 allows remainders of size pad to remain unmerged, which is what we want
                    if (!tmesh.intersect(t, e, 0, true, false) && tmesh.intersect(t, e, pad - 1, true, false))
                    {
                        // merge e (existing tensor) into t (tensor to be added)
                        // ie, enlarge t to cover e
                        tmesh.merge_tensors(t, e, -1, 0);

                        // debug
                        fmt::print(stderr, "AddNewTensors(): e was merged into t: possibly expanding t with new knot_mins [{}] knot_maxs [{}] level {}\n\n",
                                fmt::join(t.knot_mins, ","), fmt::join(t.knot_maxs, ","), t.level);
                    }
                }

                if (t.level < 0)
                    continue;

                // debug
                fmt::print(stderr, "AddNewTensors(): appending t parent_exists {} parent {} mins [{}] maxs [{}] t.level {}\n",
                        t.parent_exists, t.parent, fmt::join(t.knot_mins, ","), fmt::join(t.knot_maxs,  ","), t.level);

                // append the tensor
                int tensor_idx = tmesh.append_tensor(t.knot_mins, t.knot_maxs, t.level);

                // debug: check all spans before solving
                // TODO: comment out once the code is debugged
                mfa::NewKnots<T> nk(mfa_data, input);
                if (!nk.CheckAllSpans())
                    throw MFAError(fmt::format("AddNewTensors(): Error: failed checking all spans for input points\n"));

                // debug: check all knot vs control point quantities
                // TODO: comment out once the code is debugged
                for (auto j = 0; j < tensor_prods.size(); j++)
                    if (!tmesh.check_num_knots_ctrl_pts(j))
                        throw MFAError(fmt::format("AddNewTensors(): number of knots and control points do not agree\n"));

                // debug: confirm that all tensors will have at least p control points
                // TODO: comment out once the code is debugged
                for (auto i = 0; i < tensor_prods.size(); i++)
                {
                    if (!tmesh.check_num_ctrl_degree(i, 0))
                    {
                        auto& t = tensor_prods[i];
                        fmt::print(stderr, "Error: AddNewTensors(): After appending, tensor tidx {} knot_mins [{}] knot_maxs [{}] level {} has fewer than p control points.\n",
                                i, fmt::join(t.knot_mins, ","), fmt::join(t.knot_maxs, ","), t.level);
                        fmt::print(stderr, "\nAddNewTensors(): T-mesh after appending tensor:\n");
                        tmesh.print(false, false, false, false);
                        abort();
                    }
                }

                // solve for new control points

#ifdef MFA_ENCODE_LOCAL_SEPARABLE

                EncodeTensorLocalSeparable(tensor_idx);

#else

                EncodeTensorLocalUnified(tensor_idx);

#endif

                // debug: swap out the encoded control points for control points read from a file
// #if defined(MFA_TMESH)
//                 if (tmesh.tensor_prods.size() == 3)
//                 {
//                     fmt::print(stderr, "size of tensor_prods = {}, reading control points from a file\n", tmesh.tensor_prods.size());
//                     tmesh.ReadCtrlPtsFromFile("tmesh_ctrl_pts.txt", tmesh.tensor_prods.back());
//                 }
// #elif defined(MFA_OVERLAYS)
//                 if (tmesh.tensor_prods.size() == 4)
//                 {
//                     fmt::print(stderr, "size of tensor_prods = {}, reading control points from a file\n", tmesh.tensor_prods.size());
//                     tmesh.ReadCtrlPtsFromFile("overlays_ctrl_pts.txt", tmesh.tensor_prods.back());
//                 }
// #endif

            }   // for all tensors k to append

            return retval;
        }

#elif defined(MFA_OVERLAYS)

        // appends and encodes a vector of new tensor products
        // returns whether all tensors were successfully added
        bool AddNewTensors(vector<TensorProduct<T>>& new_tensors)
        {
            // typing shortcuts
            auto&   tmesh                   = mfa_data.tmesh;
            auto&   tensor_prods            = tmesh.tensor_prods;
            auto&   p                       = mfa_data.p;

            bool retval = true;

            for (auto k = 0; k < new_tensors.size(); k++)       // for all tensors to append
            {
                auto& t = new_tensors[k];

                if (t.level < 0)                                // tensor was removed from the schedule
                    continue;

                // debug
//                 fmt::print(stderr, "AddNewTensors(): appending t parent_exists {} parent {} mins [{}] maxs [{}] t.level {}\n",
//                         t.parent_exists, t.parent, fmt::join(t.knot_mins, ","), fmt::join(t.knot_maxs,  ","), t.level);

                // append the tensor
                int tensor_idx = tmesh.append_tensor(t.knot_mins, t.knot_maxs, t.level, t.parent_exists, t.parent);

                // solve for new control points

#ifdef MFA_ENCODE_LOCAL_SEPARABLE
                EncodeTensorLocalSeparable(tensor_idx);
#else
                EncodeTensorLocalUnified(tensor_idx);
#endif

                // debug: swap out the encoded control points for control points read from a file
// #if defined(MFA_TMESH)
//                 if (tmesh.tensor_prods.size() == 3)
//                 {
//                     fmt::print(stderr, "size of tensor_prods = {}, reading control points from a file\n", tmesh.tensor_prods.size());
//                     tmesh.ReadCtrlPtsFromFile("tmesh_ctrl_pts.txt", tmesh.tensor_prods.back());
//                 }
// #elif defined(MFA_OVERLAYS)
//                 if (tmesh.tensor_prods.size() == 4)
//                 {
//                     fmt::print(stderr, "size of tensor_prods = {}, reading control points from a file\n", tmesh.tensor_prods.size());
//                     tmesh.ReadCtrlPtsFromFile("overlays_ctrl_pts.txt", tmesh.tensor_prods.back());
//                 }
// #endif

            }   // for all tensors k to append

            return retval;
        }

#endif

        // updates and encodes existing tensors if they match any in a vector of new tensor products
        // returns number of existing tensors updated
        int UpdateExistingTensors(vector<TensorProduct<T>>& new_tensors)
        {
            int nupdated = 0;
            // typing shortcuts
            auto&   tmesh                   = mfa_data.tmesh;
            auto&   tensor_prods            = tmesh.tensor_prods;
            auto&   dom_dim                 = mfa_data.dom_dim;
            auto&   p                       = mfa_data.p;

            // debug: for checking knot spans for input points
            // TODO: comment out once the code is debugged
            mfa::NewKnots<T> nk(mfa_data, input);

            for (auto k = 0; k < new_tensors.size(); k++)
            {
                auto& t = new_tensors[k];

                if (t.level < 0)                        // tensor was removed from the schedule
                    continue;

                int tensor_idx = tmesh.update_tensor(t.knot_mins, t.knot_maxs, t.level);

                if (tensor_idx < 0)
                    continue;

                // debug
//                 fmt::print(stderr, "\nT-mesh after append\n\n");
//                 mfa_data.tmesh.print(true, true);

                // debug: check all spans before solving
                // TODO: comment out once the code is debugged
                if (!nk.CheckAllSpans())
                    throw MFAError(fmt::format("UpdateExistingTensors(): Error: failed checking all spans for input points\n"));

                // debug: check all knot vs control point quantities
                // TODO: comment out once the code is debugged
                for (auto j = 0; j < tensor_prods.size(); j++)
                    if (!tmesh.check_num_knots_ctrl_pts(j))
                        throw MFAError(fmt::format("UpdateExistingTensors(): number of knots and control points do not agree\n"));

                // debug: confirm that all tensors will have at least p control points
                // TODO: comment out once the code is debugged
                for (auto i = 0; i < tensor_prods.size(); i++)
                {
                    if (!tmesh.check_num_ctrl_degree(i, 0))
                    {
                        auto& t = tensor_prods[k];
                        fmt::print(stderr, "Error: UpdateExistingTensors(): After appending tensor k {} one of the tensors has fewer than p control points. This should not happen\n", k);
                        fmt::print(stderr, "New tensor knot_mins [{}] knot_maxs[{}] level {} parent tensor {}\n",
                                fmt::join(t.knot_mins, ","), fmt::join(t.knot_maxs, ","), t.level, t.parent);
                        fmt::print(stderr, "\nUpdateExistingTensors(): T-mesh after appending tensor k {}\n", k);
                        tmesh.print(true, true, false, false);
                        abort();
                    }
                }

                // solve for new control points
#ifdef MFA_ENCODE_LOCAL_SEPARABLE
                EncodeTensorLocalSeparable(tensor_idx);
#else
                EncodeTensorLocalUnified(tensor_idx);
#endif
                t.level = -1;                       // remove this tensor from the new tensors
                nupdated++;
            }
            return nupdated;
        }

        // constraint control points and corresponding anchors for local solve for tmesh
        // helper function for EncodeTensorLocalSeparable and EncodeTensorLocalUnified
        // this version checks all tensors, slower than looking at prev/next, but reliably finds all constraints
        void LocalSolveAllConstraints(
                const TensorProduct<T>&     tc,                 // current tensor product being solved
                MatrixX<T>&                 ctrl_pts,           // (output) constraining control points
                vector<vector<KnotIdx>>&    anchors,            // (output) corresponding anchors
                vector<TensorIdx>&          t_idx_anchors)      // (output) tensors containing corresponding anchors
        {
            const Tmesh<T>&         tmesh   = mfa_data.tmesh;
            int                     cols    = tc.ctrl_pts.cols();

            // debug
            bool debug = false;

            // mins, maxs of tc padded by degree p
            vector<KnotIdx> tc_pad_mins(dom_dim);
            vector<KnotIdx> tc_pad_maxs(dom_dim);

            // intersection of tc padded by degree p with tensor being visited
            vector<KnotIdx> intersect_mins(dom_dim);
            vector<KnotIdx> intersect_maxs(dom_dim);

            // get required sizes

            int rows = 0;                                       // number of rows required in ctrl_pts
            VectorXi npts = VectorXi::Zero(dom_dim);

            for (auto k = 0; k < tmesh.tensor_prods.size(); k++)
            {
                const TensorProduct<T>& t = tmesh.tensor_prods[k];
                if (&t == &tc)
                    continue;
                if (t.level > tc.level)
                    continue;

                // pad mins and maxs of tc
                for (auto i = 0; i < dom_dim; i++)
                {
                    int p = mfa_data.p(i);
                    tmesh.knot_idx_ofst(t, tc.knot_mins[i], -p, i, true, tc_pad_mins[i]);
                    tmesh.knot_idx_ofst(t, tc.knot_maxs[i], p, i, true, tc_pad_maxs[i]);
                }

                // intersect padded bounds with tensor t
                if (tmesh.intersects(tc_pad_mins, tc_pad_maxs, t.knot_mins, t.knot_maxs, intersect_mins, intersect_maxs))
                {
                    for (auto i = 0; i < dom_dim; i++)
                    {
                        // compute npts
                        if (mfa_data.p(i) % 2)              // odd degree
                            npts(i) = tmesh.knot_idx_dist(t, intersect_mins[i], intersect_maxs[i], i, true);
                        else                                // even degree
                            npts(i) = tmesh.knot_idx_dist(t, intersect_mins[i], intersect_maxs[i], i, false);
                    }
                }
                rows += npts.prod();
            }       // for all tensor products

            ctrl_pts.resize(rows, cols);

            anchors.resize(rows);
            t_idx_anchors.resize(rows);

            // get control points and anchors
            int cur_row = 0;
            VectorXi sub_starts(dom_dim);
            VectorXi sub_npts(dom_dim);
            VectorXi all_npts(dom_dim);
            vector<KnotIdx> anchor(dom_dim);           // one anchor
            for (auto k = 0; k < tmesh.tensor_prods.size(); k++)
            {
                const TensorProduct<T>& t = tmesh.tensor_prods[k];
                if (&t == &tc)
                    continue;
                if (t.level > tc.level)
                    continue;

                // pad mins and maxs of tc
                for (auto i = 0; i < dom_dim; i++)
                {
                    int p = mfa_data.p(i);
                    tmesh.knot_idx_ofst(t, tc.knot_mins[i], -p, i, true, tc_pad_mins[i]);
                    tmesh.knot_idx_ofst(t, tc.knot_maxs[i], p, i, true, tc_pad_maxs[i]);
                }

                // intersect padded bounds with tensor t
                if (tmesh.intersects(tc_pad_mins, tc_pad_maxs, t.knot_mins, t.knot_maxs, intersect_mins, intersect_maxs))
                {
                    for (auto i = 0; i < dom_dim; i++)
                    {
                        int p = mfa_data.p(i);
                        // compute sub_starts, sub_npts, all_npts
                        sub_starts(i) = tmesh.knot_idx_dist(t, t.knot_mins[i], intersect_mins[i], i, false);
                        if (t.knot_mins[i] == 0)
                            sub_starts(i) -= (p + 1) / 2;
                        if (mfa_data.p(i) % 2)              // odd degree
                            sub_npts(i) = tmesh.knot_idx_dist(t, intersect_mins[i], intersect_maxs[i], i, true);
                        else                                // even degree
                            sub_npts(i) = tmesh.knot_idx_dist(t, intersect_mins[i], intersect_maxs[i], i, false);
                        all_npts(i) = t.nctrl_pts(i);
                    }

                    VolIterator voliter(sub_npts, sub_starts, all_npts);
                    VectorXi ijk(dom_dim);
                    while (!voliter.done())
                    {
                        // skip MFA_NAW control points (used in odd degree cases)
                        if (t.weights(voliter.sub_full_idx(voliter.cur_iter())) != MFA_NAW)
                        {
                            // control point
                            ctrl_pts.row(cur_row) = t.ctrl_pts.row(voliter.sub_full_idx(voliter.cur_iter()));

                            // anchor
                            anchors[cur_row].resize(dom_dim);
                            voliter.idx_ijk(voliter.cur_iter(), ijk);
                            mfa_data.tmesh.ctrl_pt_anchor(t, ijk, anchor);
                            for (auto i = 0; i < dom_dim; i++)
                                anchors[cur_row][i] = anchor[i];
                            t_idx_anchors[cur_row] = k;
                            cur_row++;
                        }
                        voliter.incr_iter();
                    }   // voliter
                }   // intersects
            }   // for all tensor products

            if (cur_row < ctrl_pts.rows())          // not all control points were used because of skipping MFA_NAW
            {
                ctrl_pts.conservativeResize(cur_row, cols);
                anchors.resize(cur_row);
                t_idx_anchors.resize(cur_row);
            }
        }

        struct Constraint
        {
            VectorX<T>      ctrl_pt;                            // control point for a constraint
            vector<KnotIdx> anchor;                             // anchor corresponding to the control point
            TensorIdx       t_idx;                              // tensor containing the anchor
        };

        struct Compare
        {
            bool operator()(const Constraint& lhs, const Constraint& rhs) const
            {
                return lhs.anchor < rhs.anchor;
            }
        };

        // constraint control points and corresponding anchors for local solve for overlays
        // helper function for EncodeTensorLocalSeparable and EncodeTensorLocalUnified
        void LocalSolveOverlaysConstraints(
                TensorIdx                   tidx,               // idx of current tensor being solved
                MatrixX<T>&                 ctrl_pts,           // (output) constraining control points
                vector<vector<KnotIdx>>&    anchors,            // (output) corresponding anchors
                vector<TensorIdx>&          t_idx_anchors)      // (output) tensors containing corresponding anchors
        {
            const Tmesh<T>&         tmesh   = mfa_data.tmesh;

            Constraint                  constraint;             // one instance of a constraint
            set<Constraint, Compare>    constraints;            // all constraints as an std:set w/o duplicates

            // current and parent tensor
            auto& tc = tmesh.tensor_prods[tidx];
            if (!tc.parent_exists)
                throw MFAError(fmt::format("LocalSolveOverlaysContraints: parent tensor does not exist"));
            const TensorProduct<T>* t = &tc;                          // initialize to candidate tensor, will be set to parent later

            int cols    = tc.ctrl_pts.cols();

            // mins, maxs of tc padded by degree p
            vector<KnotIdx> tc_pad_mins(dom_dim);
            vector<KnotIdx> tc_pad_maxs(dom_dim);

            // intersection of tc padded by degree p with tensor being visited
            vector<KnotIdx> intersect_mins(dom_dim);
            vector<KnotIdx> intersect_maxs(dom_dim);

            // sizes of the vol iterator
            VectorXi sub_starts(dom_dim);
            VectorXi sub_npts(dom_dim);
            VectorXi all_npts(dom_dim);


            VectorXi ijk(dom_dim);
            vector<KnotIdx> anchor(dom_dim);                    // one anchor

            while (t->parent_exists)                            // trace parents back up to root while intersections exist between the candidate and its ancestors
            {
                int parent_tidx = t->parent;
                t = &(tmesh.tensor_prods[parent_tidx]);

                // mins, maxs of tc padded by degree p
                for (auto i = 0; i < dom_dim; i++)
                {
                    int p = mfa_data.p(i);
                    tmesh.knot_idx_ofst(*t, tc.knot_mins[i], -p, i, true, tc_pad_mins[i]);
                    tmesh.knot_idx_ofst(*t, tc.knot_maxs[i], p, i, true, tc_pad_maxs[i]);
                }

                if (!tmesh.intersects(tc_pad_mins, tc_pad_maxs, t->knot_mins, t->knot_maxs, intersect_mins, intersect_maxs))
                    break;

                // set up the vol iterator for control points
                for (auto i = 0; i < dom_dim; i++)
                {
                    int p = mfa_data.p(i);
                    // compute sub_starts, sub_npts, all_npts
                    sub_starts(i) = tmesh.knot_idx_dist(*t, t->knot_mins[i], intersect_mins[i], i, false);
                    if (t->knot_mins[i] == 0)
                        sub_starts(i) -= (p + 1) / 2;
                    if (mfa_data.p(i) % 2)                      // odd degree
                        sub_npts(i) = tmesh.knot_idx_dist(*t, intersect_mins[i], intersect_maxs[i], i, true);
                    else                                        // even degree
                        sub_npts(i) = tmesh.knot_idx_dist(*t, intersect_mins[i], intersect_maxs[i], i, false);
                    all_npts(i) = t->nctrl_pts(i);
                }

                VolIterator voliter(sub_npts, sub_starts, all_npts);

                // traverse the vol iterator
                while (!voliter.done())
                {
                    // anchor
                    voliter.idx_ijk(voliter.cur_iter(), ijk);
                    tmesh.ctrl_pt_anchor(*t, ijk, anchor);

                    // skip if knot is inside the child or if it is in a deeper level
                    vector<TensorIdx> lookup_tidxs;
                    bool lookup_success = false;
                    lookup_success = tmesh.lookup_tensor(anchor, lookup_tidxs);

                    // debug
                    // TODO: unsure whether this should be fatal, or if it can happen
                    if (!lookup_success)
                        throw MFAError(fmt::format("LocalSolveOverlaysConstraints: anchor [{}] not found in any tensor\n", fmt::join(anchor, ",")));

                    // save constraint
                    if (!tmesh.in(anchor, tc.knot_mins, tc.knot_maxs) && lookup_success && lookup_tidxs.back() == parent_tidx)
                    {
                        constraint.ctrl_pt = t->ctrl_pts.row(voliter.sub_full_idx(voliter.cur_iter()));
                        constraint.anchor  = anchor;
                        constraint.t_idx   = parent_tidx;
                        constraints.insert(constraint);             // set insertion guarantees uniqueness
                    }
                    voliter.incr_iter();
                }
            }       // while t->parent_exists

            ctrl_pts.resize(constraints.size(), cols);
            anchors.resize(constraints.size());
            t_idx_anchors.resize(constraints.size());

            // copy constraints from the set to the final structures
            auto it = constraints.begin();
            for (auto i = 0; i < ctrl_pts.rows(); i++)
            {
                ctrl_pts.row(i)     = it->ctrl_pt;
                anchors[i]          = it->anchor;
                t_idx_anchors[i]    = it->t_idx;
                it++;

                // debug
//                 if (tidx == 3)
//                     fmt::print(stderr, "LocalSolveOverlaysConstraints: saving ctrl pt ijk [{}] anchor [{}] P {} from t_idx {}\n",
//                             ijk.transpose(), fmt::join(anchors[i], ","), ctrl_pts.row(i), t_idx_anchors[i]);
            }
        }

        // 1d encoding and 1d decoding
        // adds knots error spans from all curves in all directions (into a set)
        // adds knots in middles of spans that have error higher than the limit
        // returns true if done, ie, no knots are inserted
        bool OrigNewKnots_curve(
                vector<vector<T>>&  new_knots,                              // (output) new knots
                T                   err_limit,                              // max allowable error
                const VectorX<T>&   extents,                                // extents in each dimension, for normalizing error (size 0 means do not normalize)
                int                 iter)                                   // iteration number of caller (for debugging)
        {
            int     pt_dim          = mfa_data.tmesh.tensor_prods[0].ctrl_pts.cols();    // control point dimensonality
            size_t  tot_nnew_knots  = 0;                                            // total number of new knots found
            new_knots.resize(dom_dim);
            vector<vector<int>> new_levels(dom_dim);

            for (auto& t : mfa_data.tmesh.tensor_prods)                             // for all tensor products in the tmesh
            {
                // check and assign main quantities
                VectorXi n = t.nctrl_pts - VectorXi::Ones(dom_dim);        // number of control point spans in each domain dim
                VectorXi m = input.ndom_pts()  - VectorXi::Ones(dom_dim);    // number of input data point spans in each domain dim

                // resize control points and weights
                t.ctrl_pts.resize(t.nctrl_pts.prod(), mfa_data.max_dim - mfa_data.min_dim + 1);
                t.weights = VectorX<T>::Ones(t.ctrl_pts.rows());

                for (size_t k = 0; k < dom_dim; k++)                       // for all domain dimensions
                {
                    new_knots[k].resize(0);
                    new_levels[k].resize(0);

                    // for now set weights to 1, TODO: get weights from elsewhere
                    // NB: weights are for all n + 1 control points, not just the n -1 interior ones
                    VectorX<T> weights = VectorX<T>::Ones(n(k) + 1);

                    // temporary control points for one curve
                    MatrixX<T> temp_ctrl = MatrixX<T>::Zero(t.nctrl_pts(k), pt_dim);

                    // error spans for one curve and for worst curve
                    set<int> err_spans;

                    // maximum number of domain points with error greater than err_limit and their curves
                    size_t max_nerr     =  0;

                    // N is a matrix of (m + 1) x (n + 1) scalars that are the basis function coefficients
                    //  _                          _
                    // |  N_0(u[0])   ... N_n(u[0]) |
                    // |     ...      ...      ...  |
                    // |  N_0(u[m])   ... N_n(u[m]) |
                    //  -                          -
                    // TODO: N is going to be very sparse when it is large: switch to sparse representation
                    // N has semibandwidth < p  nonzero entries across diagonal
                    MatrixX<T> N = MatrixX<T>::Zero(m(k) + 1, n(k) + 1);    // coefficients matrix

                    for (int i = 0; i < N.rows(); i++)                      // the rows of N
                    {
                        // TODO: hard-coded for single tensor
                        int span = mfa_data.tmesh.FindSpan(k, input.params->param_grid[k][i], mfa_data.tmesh.tensor_prods[0]);
#if defined(MFA_TMESH) || defined(MFA_OVERLAYS)     // tmesh or overlays version
                        mfa_data.BasisFuns(k, input.params->param_grid[k][i], span, N, i);
#else                   // original version for one tensor product
                        mfa_data.OrigBasisFuns(k, input.params->param_grid[k][i], span, N, i);
#endif
                    }

                    // TODO: NtN is going to be very sparse when it is large: switch to sparse representation
                    // NtN has semibandwidth < p + 1 nonzero entries across diagonal
                    MatrixX<T> NtN = N.transpose() * N;

                    // R is the right hand side needed for solving NtN * P = R
                    MatrixX<T> R(N.cols(), pt_dim);

                    // P are the unknown interior control points and the solution to NtN * P = R
                    // NtN is positive definite -> do not need pivoting
                    // TODO: use a common representation for P and ctrl_pts to avoid copying
                    MatrixX<T> P(N.cols(), pt_dim);

                    size_t ncurves   = input.domain.rows() / input.ndom_pts(k);     // number of curves in this dimension
                    int nsame_steps  = 0;                                   // number of steps with same number of erroneous points
                    int n_step_sizes = 0;                                   // number of step sizes so far

                    // starting step size over curves
                    size_t s0 = ncurves / 2 > 0 ? ncurves / 2 : 1;

#ifdef MFA_CHECK_ALL_CURVES
                    s0              = 1;
                    max_num_curves  = ncurves;
#endif

                    for (size_t s = s0; s >= 1 && ncurves / s <= max_num_curves; s /= 2)     // for all step sizes over curves
                    {
                        bool new_max_nerr = false;                          // this step size changed the max_nerr

                        for (size_t j = 0; j < ncurves; j++)                // for all the curves in this dimension
                        {
                            // each time the step changes, shift start of s-th curves by one (by subtracting
                            // n_step-sizes below)
                            if (j >= n_step_sizes && (j - n_step_sizes) % s == 0)           // this is one of the s-th curves; compute it
                            {
                                // compute R from input domain points
                                RHS(k, N, R, weights, input.g.co[k][j]);

                                // rationalize NtN
                                MatrixX<T> NtN_rat = NtN;
                                mfa_data.Rationalize(k, weights, N, NtN_rat);

                                // solve for P
#ifdef WEIGH_ALL_DIMS                                                       // weigh all dimensions
                                P = NtN_rat.ldlt().solve(R);
#else                                                                       // don't weigh domain coordinate (only range)
                                // TODO: avoid 2 solves?
                                MatrixX<T> P2(P.rows(), P.cols());
                                P = NtN.ldlt().solve(R);                    // nonrational domain coordinates
                                P2 = NtN_rat.ldlt().solve(R);               // rational range coordinate
                                for (auto i = 0; i < P.rows(); i++)
                                    P(i, P.cols() - 1) = P2(i, P.cols() - 1);
#endif

                                // compute the error on the curve (number of input points with error > err_limit)
                                size_t nerr = ErrorCurve(k, t, input.g.co[k][j], P, weights, extents, err_spans, err_limit);

                                if (nerr > max_nerr)
                                {
                                    max_nerr     = nerr;
                                    new_max_nerr = true;
                                }
                            }
                        }                                                   // curves in this dimension

                        // stop refining step if no change
                        if (max_nerr && !new_max_nerr)
                            nsame_steps++;
                        if (nsame_steps == 2)
                            break;

                        n_step_sizes++;
                    }                                                       // step sizes over curves

                    // free R, NtN, and P
                    R.resize(0, 0);
                    NtN.resize(0, 0);
                    P.resize(0, 0);

                    // add new knots in the middle of spans with errors
                    new_knots[k].resize(err_spans.size());
                    new_levels[k].resize(new_knots[k].size());
                    tot_nnew_knots += new_knots[k].size();
                    size_t i = 0;                                           // index into new_knots
                    for (set<int>::iterator it = err_spans.begin(); it != err_spans.end(); ++it)
                    {
                        // debug
                        assert(*it < t.nctrl_pts[k]);                       // not trying to go beyond the last span

                        new_knots[k][i] = (mfa_data.tmesh.all_knots[k][*it] + mfa_data.tmesh.all_knots[k][*it + 1]) / 2.0;
                        new_levels[k][i] = t.level;
                        i++;
                    }

                    // print progress
//                     fprintf(stderr, "\rdimension %ld of %d encoded\n", k + 1, dom_dim);
                }                                                           // domain dimensions

                // debug
//                 for (auto i = 0; i < mfa_data.dom_dim; i++)
//                     fmt::print(stderr, "new_knots in dim {}: [{}]\n", i, fmt::join(new_knots[i], ","));

                // insert the new knots
                mfa::NewKnots<T> nk(mfa_data, input);
                vector<vector<KnotIdx>> unused(dom_dim);
                nk.OrigInsertKnots(new_knots, new_levels, unused);

                // increase number of control points, weights, basis functions
                for (auto k = 0; k < dom_dim; k++)
                {
                    t.nctrl_pts(k) += new_knots[k].size();
                }
                auto tot_nctrl_pts = t.nctrl_pts.prod();
                t.ctrl_pts.resize(tot_nctrl_pts, t.ctrl_pts.cols());
                t.weights =  VectorX<T>::Ones(tot_nctrl_pts);
                mfa_data.tmesh.tensor_knot_idxs(t);
            }                                                               // tensor products

            return(tot_nnew_knots ? 0 : 1);
        }

    public:
        // Writes collocation matrix N to a file in triplet format (row-major order)
        void dumpCollocationMatrix(string name = "")
        {
            string filename = "N_encode" + name + ".txt";

            if (verbose >= 2)
            {
                fmt::print(stderr, "DEBUG: Dumping collocation matrix to {}\n", filename);
            }

            if (input.is_structured())
            {
                fmt::print(stderr, "WARNING: dumpCollocationMatrix is not yet supported for structured input.\n");
                return;
            }

            std::ofstream os;
            os.open(filename);

            TensorProduct<T>& t = mfa_data.tmesh.tensor_prods[0];

            // control point strides
            VectorXi cps = VectorXi::Ones(dom_dim); 
            for (int k = 1; k < dom_dim; k++)
            {
                cps(k) = cps(k-1) * t.nctrl_pts(k-1);
            }

            // Prep for evaluating basis functions
            VectorXi            q = mfa_data.p + VectorXi::Ones(dom_dim);  // order of basis funs
            BasisFunInfo<T>     bfi(q);                                             // buffers for basis fun evaluation
            vector<vector<T>>  lB(dom_dim);                               // stores value of basis funs
            for (int k = 0; k < dom_dim; k++)
            {
                lB[k].resize(q[k]);
            }

            VectorXi ctrl_starts(dom_dim);                                 // subvolume ctrl pt indices in each dimension
            VectorXi spans(dom_dim);                                       // current knot span in each dimension

            // Iterate thru every point in subvolume given by tensor
            VectorX<T> param(input.dom_dim);
            for (auto input_it = input.begin(), input_end = input.end(); input_it != input_end; ++input_it)
            {
                input_it.params(param);

                // Compute basis functions at input point
                for (auto k = 0; k < dom_dim; k++)
                {
                    int p   = mfa_data.p(k);
                    T   u   = param(k);

                    spans[k] = mfa_data.tmesh.FindSpan(k, u);

                    ctrl_starts(k) = spans[k] - p - t.knot_mins[k];

                    mfa_data.FastBasisFuns(k, u, spans[k], lB[k], bfi);
                }

                // Compute matrix value and insert into Nt
                VolIterator ctrl_vol_iter(q);
                while (!ctrl_vol_iter.done())
                {
                    int ctrl_idx_full = 0;
                    T coeff_prod = 1;
                    for (int k = 0; k < dom_dim; k++)
                    {
                        int idx = ctrl_vol_iter.idx_dim(k);
                        ctrl_idx_full += (idx + ctrl_starts(k)) * cps(k);
                        coeff_prod *= lB[k][idx];
                    }

                    if (coeff_prod != 0)
                    {
                        // Rows correspond to data, columns to control points
                        int row = input_it.idx();
                        int col = ctrl_idx_full;
                        fmt::print(os, "{} {} {}\n", row, col, coeff_prod);
                    }

                    ctrl_vol_iter.incr_iter();
                }
            }

            os.close();

            return;
        }
    };          // Encoder class
}           // mfa namespace

#endif

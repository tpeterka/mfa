
// decoder object
//
// Tom Peterka
// Argonne National Laboratory
// tpeterka@mcs.anl.gov
//--------------------------------------------------------------

#ifndef _DECODE_HPP
#define _DECODE_HPP

#include    <atomic>
#include    <memory>
#include    <mutex>
#include    <set>
#include    <mfa/mfa.hpp>
#include    <mpi.h>     // for MPI_Wtime() only

#ifdef MFA_KOKKOS
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;
    using MemorySpace = ExecutionSpace::memory_space;
#define MFA_MAXP1 15
#define MFA_MAX_DIM 7
#endif
//#define  PRINT_DEBUG2
namespace mfa
{
    template <typename T>                                   // float or double
    struct MFA;

    template <typename T>
    class Decoder;

    template <typename T>                                   // float or double
    struct DecodeInfo
    {
        vector<MatrixX<T>>  N;                              // basis functions in each dim.
        vector<VectorX<T>>  temp;                           // temporary point in each dim.
        vector<int>         span;                           // current knot span in each dim.
        vector<int>         n;                              // number of control point spans in each dim
        vector<int>         iter;                           // iteration number in each dim.
        VectorX<T>          ctrl_pt;                        // one control point
        int                 ctrl_idx;                       // control point linear ordering index
        VectorX<T>          temp_denom;                     // temporary rational NURBS denominator in each dim
        vector<MatrixX<T>>  ders;                           // derivatives in each dim.

        DecodeInfo(const MFA_Data<T>&   mfa_data,           // current mfa
                   const VectorXi&      derivs)             // derivative to take in each domain dim. (0 = value, 1 = 1st deriv, 2 = 2nd deriv, ...)
                                                            // pass size-0 vector if unused
        {
            N.resize(mfa_data.p.size());
            temp.resize(mfa_data.p.size());
            span.resize(mfa_data.p.size());
            n.resize(mfa_data.p.size());
            iter.resize(mfa_data.p.size());
            ctrl_pt.resize(mfa_data.tmesh.tensor_prods[0].ctrl_pts.cols());
            temp_denom = VectorX<T>::Zero(mfa_data.p.size());
            ders.resize(mfa_data.p.size());

            for (size_t i = 0; i < mfa_data.dom_dim; i++)
            {
                temp[i]    = VectorX<T>::Zero(mfa_data.tmesh.tensor_prods[0].ctrl_pts.cols());
                // TODO: hard-coded for one tensor product
                N[i]       = MatrixX<T>::Zero(1, mfa_data.tmesh.tensor_prods[0].nctrl_pts(i));
                if (derivs.size() && derivs(i))
                    // TODO: hard-coded for one tensor product
                    ders[i] = MatrixX<T>::Zero(derivs(i) + 1, mfa_data.tmesh.tensor_prods[0].nctrl_pts(i));
            }
        }

        // reset decode info
        // version for recomputing basis functions
        void Reset(const MFA_Data<T>&   mfa_data,           // current mfa
                   const VectorXi&      derivs)             // derivative to take in each domain dim. (0 = value, 1 = 1st deriv, 2 = 2nd deriv, ...)
                                                            // pass size-0 vector if unused
        {
            temp_denom.setZero();
            for (auto i = 0; i < mfa_data.dom_dim; i++)
            {
                temp[i].setZero();
                iter[i] = 0;
                N[i].setZero();
                if (derivs.size() && derivs(i))
                    ders[i].setZero();
            }
        }

        // reset decode info
        // version for saved basis functions
        void Reset_saved_basis(const MFA_Data<T>&   mfa_data)    // current mfa
        {
            temp_denom.setZero();
            for (auto i = 0; i < mfa_data.dom_dim; i++)
            {
                temp[i].setZero();
                iter[i] = 0;
            }
        }
    };

    // Custom DecodeInfo to be used with FastVolPt, FastGrad
    template <typename T>
    struct FastDecodeInfo
    {
        const Decoder<T>&   decoder;            // reference to decoder which uses this FastDecodeInfo
        BasisFunInfo<T>     bfi;                // struct with pre-allocated scratch space for basis function computation
        const int           dom_dim;            // domain dimension of model

        vector<vector<T>>           N;          // stores basis functions
        vector<vector<vector<T>>>   D;          // stores derivatives of basis functions
        T***                        M;          // aliases D for faster iteration in FastGrad
        vector<vector<T>>           t;          // stores intermediate sums from k-mode vector products
        vector<vector<vector<T>>>   td;         // stores intermediate sums from k-mode vector products (FastGrad version)

        int                         nders;      // number of derivatives currently supported by D & M
        vector<int>                 span;       // vector to hold spans which contain the given parameter
        int                         ctrl_idx;   // index of the current control point

        FastDecodeInfo(const Decoder<T>& decoder_) :
            decoder(decoder_),
            dom_dim(decoder.dom_dim),
            nders(0),
            M(nullptr),
            bfi(decoder.q)
        {
            N.resize(dom_dim);
            span.resize(dom_dim);

            for (size_t i = 0; i < dom_dim; i++)
            {
                N[i].resize(decoder.q[i], 0);
            }

            // t and td are multi-dim arrays containing intermediate sums formed by k-mode vector products
            t.resize(dom_dim);
            td.resize(dom_dim+1);            
            for (int i = 0; i < dom_dim - 1; i++)
            {
                t[i].resize(decoder.tot_iters / decoder.ds[i+1]);

            }
            t[dom_dim-1].resize(1);

            for (int d = 0; d < dom_dim + 1; d++)
            {
                td[d].resize(dom_dim);
                for (int i = 0; i < dom_dim - 1; i++)
                {
                    td[d][i].resize(decoder.tot_iters / decoder.ds[i+1]);
                }
                td[d][dom_dim-1].resize(1);
            }
        }

        ~FastDecodeInfo()
        {
            DeleteM();
        }

        void DeleteM()
        {
            if (M == nullptr)
                return;
            else
            {
                for (int d = 0; d < dom_dim + 1; d++)
                {
                    //Note: We do NOT want to delete M[d][k], since this points to some vector which is managed elsewhere
                    delete[] M[d];
                    M[d] = nullptr;
                }
                delete[] M;
                M = nullptr;
            }
        }

        // D is a 3d array holding the derivatives of each basis function in each dimension.
        // For D[k][d][i],
        //      k = dimension in parameter space
        //      d = derivative order (0 = value)
        //      i = index of basis function, i = 0,...,p
        //     D.size() = dom_dim;  and D[d].size() = nders+1 for each d
        //
        // M is a 3d array with DIFFERENT semantic meaning of indices.
        // M[d] contains the values to multiply in order to compute the derivative of a tensor-product basis function in the dth direction
        //      M[d][d] is an array of the (nder)^th derivatives of basis functions in direction d
        //      M[d][k] is an array of the basis functions in direction k (when d != k)
        // The idea is that 
        //      M[d][0][i] * M[d][1][i] * ... * M[d][dom_dim-1][i]
        // will always be the value of the derivative of a tensor-product basis function in the d^th direction.
        // Thus no "if" logic is needed to switch between multiplying by values or by derivatives in FastGrad, etc
        // 
        // M is a collection of pointers which aliases D; we do not want to move any actual basis function values into M
        void ResizeDers(int nders)
        {
            D.resize(dom_dim);
            for (int k = 0; k < dom_dim; k++)
            {
                D[k].resize(nders + 1);
                for (int d = 0; d < nders + 1; d++)
                {
                    D[k][d].resize(decoder.q[k], 0);
                }
            }

            // Reset alias matrix M
            DeleteM();
            M = new T**[dom_dim+1];
            for (int d = 0; d < dom_dim + 1; d++)
            {
                M[d] = new T*[dom_dim];
                for (int k = 0; k < dom_dim; k++)
                {
                    if (k == d)
                    {
                        M[d][k] = &(D[k][nders][0]);    // point to start of D[k][nders]
                    }
                    else
                    {
                        M[d][k] = &(D[k][0][0]);        // point to start of D[k][0]
                    }
                }
            }
        }

        // reset fast decode info
        void Reset()
        {
            // FastVolPt, FastGrad do not require FastDecodeInfo to be reset as written
        }
    };

    // timing data for debugging
    struct DecodeTimes
    {
        double  volpt_tmesh;
        double  anchors_extents;
        double  tensors;
        double  ctrl_pts;

        DecodeTimes() : volpt_tmesh(0.0),
        anchors_extents(0.0),
        tensors(0.0),
        ctrl_pts(0.0)
        {}

        void print()
        {
            fmt::print(stderr, "decode times: volpt_tmesh {:.3f} anchors_extents {:.3f} tensors {:.3f} ctrl_pts {:.3f}\n",
                    volpt_tmesh, anchors_extents, tensors, ctrl_pts);
        }
    };

    template <typename T>                               // float or double
    class Decoder
    {
        friend FastDecodeInfo<T>;

    private:
        const MFA_Data<T>&  mfa_data;                   // the mfa data model
        const int           dom_dim;
        const int           var_dim;
        const int           tot_iters;                  // total iterations in flattened decoding of all dimensions
        MatrixXi            ct;                         // coordinates of first control point of curve for given iteration
                                                        // of decoding loop, relative to start of box of
                                                        // control points
        VectorXi            cs;                         // control point stride (only in decoder, not mfa)
        vector<int>         ds; // subvolume stride
        VectorXi            jumps;                      // total jump in index from start ctrl_idx for each ctrl point
        int                 q0;                         // p+1 in first dimension (used for FastVolPt)
        vector<int>         q;

        int                 verbose;                    // output level

        DecodeTimes         decode_times;               // debug

#ifdef MFA_OVERLAYS
        // cache of the per-control-point data used by VolPt_tmesh and VolPt_tmesh_contribs that depends only on the
        // structure of the t-mesh (knots, levels, tensor extents), not on the parameter being decoded:
        // whether the tensor owns the anchor of the control point, and the local knot vector values in each dim.
        // built lazily (once, thread-safe) on the first decode; validated against tensor and knot counts and tensor
        // extents on every decode, falling back to the uncached computation if the t-mesh changed.
        // assumes knot levels are not changed while the decoder is in use without also changing the above.
        //
        // each entry is filled on first use (lock-free): a thread claims the entry (state 0 -> 1), computes it, and
        // publishes it (state 2 = owned, 3 = not owned). A thread that finds an entry being filled by another thread
        // computes the values itself without caching them. The cached values are bitwise identical to the uncached ones.
        //
        // the snapshot used for validation is limited to sizes and tensor extents (cheap enough to check on every
        // decode). A change in knot levels or knot values without a change in the number of knots or tensor extents
        // is not detected; no decoder is kept alive across such changes (knot insertion always adds knots).
        struct TmeshDecodeCache
        {
            std::once_flag                              init;
            bool                                        usable = false;
            vector<size_t>                              nknots;     // all_knots[dim].size() at init
            vector<vector<KnotIdx>>                     knot_mins;  // knot_mins of each tensor at init
            vector<vector<KnotIdx>>                     knot_maxs;  // knot_maxs of each tensor at init
            vector<VectorXi>                            nctrl_pts;  // nctrl_pts of each tensor at init
            vector<size_t>                              t_ofst;     // offset of first control point of each tensor
            vector<int>                                 koff;       // offset of local knots of dim i in one entry
            int                                         kstride = 0;// number of local knot values per control point
            std::unique_ptr<std::atomic<unsigned char>[]> state;    // 0: empty, 1: being filled, 2: owned, 3: not owned
            std::unique_ptr<T[]>                        knots;      // local knot values [ctrl pt * kstride + koff[dim] + n]
        };

        // scratch space for one decoded point
        struct TmeshDecodeScratch
        {
            vector<KnotIdx>             anchor;                     // anchor of control point
            vector<vector<KnotIdx>>     local_knot_idxs;            // local knot vectors in index space
            vector<T>                   knots;                      // local knot values of all dims (uncached)
            vector<T>                   N;                          // basis function scratch space
            VectorXi                    sub_starts;
            VectorXi                    sub_ends;
            VectorXi                    ijk;
        };
        std::shared_ptr<TmeshDecodeCache>   tmesh_cache;
#endif

    public:

        Decoder(
                const MFA_Data<T>&  mfa_data_,              // MFA data model
                int                 verbose_) :             // debug level
            mfa_data(mfa_data_),
            dom_dim(mfa_data_.dom_dim),
            var_dim(mfa_data.dim()),
            tot_iters((mfa_data.p + VectorXi::Ones(dom_dim)).prod()),
            q0(mfa_data_.p(0)+1),
            verbose(verbose_)
        {
            // ensure that encoding was already done
            if (!mfa_data.p.size()                               ||
                !mfa_data.tmesh.all_knots.size()                 ||
                !mfa_data.tmesh.tensor_prods.size()              ||
                !mfa_data.tmesh.tensor_prods[0].nctrl_pts.size() ||
                !mfa_data.tmesh.tensor_prods[0].ctrl_pts.size())
            {
                fmt::print(stderr, "ERROR: Decoder attempting to decode before encoding.\n");
                exit(0);
            }

#ifdef MFA_OVERLAYS
            tmesh_cache = std::make_shared<TmeshDecodeCache>();
#endif

            // initialize decoding data structures
            // TODO: hard-coded for first tensor product only
            // needs to be expanded for multiple tensor products, maybe moved into the tensor product
            cs = VectorXi::Ones(mfa_data.dom_dim);
            ds.resize(dom_dim, 1);
            q.resize(dom_dim);
            for (size_t i = 0; i < mfa_data.p.size(); i++)   // for all dims
            {
                q[i] = mfa_data.p(i) + 1;
                if (i > 0)
                {
                    cs[i] = cs[i - 1] * mfa_data.tmesh.tensor_prods[0].nctrl_pts[i - 1];
                    ds[i] = ds[i - 1] * q[i - 1];
                }
            }
            ct.resize(tot_iters, mfa_data.p.size());

            // compute coordinates of first control point of curve corresponding to this iteration
            // these are relative to start of the box of control points located at co
            for (int i = 0; i < tot_iters; i++)      // 1-d flattening all n-d nested loop computations
            {
                int div = tot_iters;
                int i_temp = i;
                for (int j = mfa_data.p.size() - 1; j >= 0; j--)
                {
                    div      /= (mfa_data.p(j) + 1);
                    ct(i, j) =  i_temp / div;
                    i_temp   -= (ct(i, j) * div);
                }
            }

            jumps = ct * cs;
        }

        ~Decoder() {}

        // computes approximated points from a given set of parameter values  and an n-d NURBS volume
        // P&T eq. 9.77, p. 424
        // assumes ps contains parameter values to decode at; 
        // decoded points store in ps
        void DecodePointSet(
                        PointSet<T>&    ps,                     // PointSet containing parameters to decode at
                        int             min_dim,                // first dimension to decode
                        int             max_dim,                // last dimension to decode
                const   VectorXi&       derivs = VectorXi())    // derivative to take in each domain dim. (0 = value, 1 = 1st deriv, 2 = 2nd deriv, ...)
                                                                // pass size-0 vector if unused
        {
#if defined(MFA_OVERLAYS) && defined(MFA_DECODE_BOX) && !defined(MFA_KOKKOS)
            // structured points: decode tiles of the grid with per-tile tables (see MFA_DECODE_BOX in mfa.hpp)
            if (ps.is_structured() && 0 == derivs.size())
            {
                DecodeGridBox(ps.domain, min_dim, ps.params->param_grid, ps.ndom_pts());
                return;
            }
#endif

#ifdef MFA_TBB                                          // TBB version, faster (~3X) than serial
            // thread-local DecodeInfo
            // ref: https://www.threadingbuildingblocks.org/tutorial-intel-tbb-thread-local-storage
            enumerable_thread_specific<DecodeInfo<T>> thread_decode_info(mfa_data, derivs);

            static affinity_partitioner ap;
            parallel_for (blocked_range<size_t>(0, ps.npts), [&](blocked_range<size_t>& r)
            {
                auto pt_it  = ps.iterator(r.begin());
                auto pt_end = ps.iterator(r.end());
                VectorX<T>  cpt(mfa_data.dim());              // evaluated point
                VectorX<T>  param(dom_dim);    // vector of param values
                VectorXi    ijk(dom_dim);      // vector of param indices (structured grid only)
                for (; pt_it != pt_end; ++pt_it)            // for all points
                {
                    pt_it.params(param);

                    // compute approximated point for this parameter vector

#if defined(MFA_TMESH) || defined(MFA_OVERLAYS)   // tmesh/overlays version

                    if (pt_it.idx() == 0 && verbose >= 2)
                        fmt::print(stderr, "DEBUG: DecodePointSet: Using VolPt_tmesh w/ TBB over points\n");
                    VolPt_tmesh(param, cpt, false);

#else               // original version for one tensor product

                    VolPt(param, cpt, thread_decode_info.local(), mfa_data.tmesh.tensor_prods[0], derivs);

                    // debug
                    if (pt_it.idx() == 0 && verbose >= 2)
                        fmt::print(stderr, "DEBUG: DecodePointSet: Using VolPt w/ TBB over points\n");

#endif

                    ps.domain.block(pt_it.idx(), min_dim, 1, mfa_data.dim()) = cpt.transpose();
                }
            }, ap);
            if (verbose >= 2)
            {
                fmt::print(stderr, "DEBUG:   ->100 % decoded\n");
//                 decode_times.print();
            }

#endif              // end TBB version

#if defined(MFA_SERIAL) || defined (MFA_KOKKOS)
            // use DecodeGrid for structured case that already has KOKKOS
            if (ps.is_structured() && 0 == derivs.size() )
            {
                auto pt_min = ps.begin();
                auto pt_max = ps.last();
                VectorX<T>   min_params(dom_dim), max_params(dom_dim);
                pt_min.params(min_params);
                pt_max.params(max_params);
                // TODO: This is incorrect. Using DecodeGrid here will always decode on an equispaced
                //       grid.  However, ps may be structured and not equispaced. This method should
                //       decode on EXACTLY the parameters of ps.
                //
                //      This was added because DecodeGrid has a KOKKOS implementation. Need to find another
                //      place to put this, or simply extend the KOKKOS to arbitrary structured grids
                if (verbose >= 2)
                    fmt::print(stderr, "DEBUG: DecodePointSet: Using DecodeGrid w/o TBB (serial or kokkos)\n");
                DecodeGrid(ps.domain, min_dim, max_dim, min_params, max_params, ps.g.ndom_pts );
            }
            else
            {
                DecodeInfo<T> decode_info(mfa_data, derivs);    // reusable decode point info for calling VolPt repeatedly
                VectorX<T> cpt(mfa_data.dim());                       // evaluated point
                VectorX<T> param(dom_dim);            // parameters for one point
                VectorXi   ijk(dom_dim);      // vector of param indices (structured grid only)

                auto pt_it  = ps.begin();
                auto pt_end = ps.end();
                for (; pt_it != pt_end; ++pt_it)
                {
                    // Get parameter values and indices at current point
                    pt_it.params(param);

                    // compute approximated point for this parameter vector

#if defined(MFA_TMESH) || defined(MFA_OVERLAYS)    // tmesh/ovelays version

                    if (pt_it.idx() == 0 && verbose >= 2)
                        fmt::print(stderr, "DEBUG: DecodePointSet: Using VolPt_tmesh w/o TBB (serial or kokkos)\n");

                    VolPt_tmesh(param, cpt);

#else               // original version for one tensor product

                    if (pt_it.idx() == 0 && verbose >= 2)
                        fmt::print(stderr, "DEBUG: DecodePointSet: Using VolPt w/o TBB (serial or kokkos)\n");

                    VolPt(param, cpt, decode_info, mfa_data.tmesh.tensor_prods[0], derivs);

#endif

                    ps.domain.block(pt_it.idx(), min_dim, 1, mfa_data.dim()) = cpt.transpose();

                    // print progress
                    if (verbose >= 2)
                        if (pt_it.idx() > 0 && ps.npts >= 100 && pt_it.idx() % (ps.npts / 100) == 0)
                            fmt::print(stderr, "\rDEBUG:   ->{:.0} % decoded", (T)pt_it.idx() / (T)(ps.npts) * 100);
               }
                if (verbose >= 2)
                {
                    fmt::print(stderr, "\rDEBUG:   ->100 % decoded\n");
    //                 decode_times.print();
                }
            }
#endif  // end serial/kokkos version
        }

        void AxisIntegral(  int                     dim,
                            T                       u0,
                            T                       u1,
                            const VectorX<T>&       params, // params at which axis line is fixed (we ignore params(dim))
                                  VectorX<T>&       output)
        {
            assert(params.size() == dom_dim);
            assert(output.size() == mfa_data.dim());
            assert(dim >= 0 && dim < dom_dim);
            const TensorProduct<T>& tensor = mfa_data.tmesh.tensor_prods[0]; // TODO hard-coded

            BasisFunInfo<T> bfi(mfa_data.p + VectorXi::Constant(dom_dim, 2));
            output = VectorX<T>::Zero(mfa_data.dim());     // reset output to zero

            VectorXi            spans(dom_dim);
            vector<MatrixX<T>>  N(dom_dim);                           // basis functions in each dim.

            for (int i = 0; i < dom_dim; i++)
            {
                if (i == dim) continue;
                else
                {
                    N[i]       = MatrixX<T>::Zero(1, tensor.nctrl_pts(i));

                    spans(i) = mfa_data.tmesh.FindSpan(i, params(i), tensor);
                    mfa_data.BasisFuns(i, params(i), spans[i], N[i], 0);
                }
            }

            T span0 = mfa_data.tmesh.FindSpan(dim, u0, tensor); 
            T span1 = mfa_data.tmesh.FindSpan(dim, u1, tensor);
            spans(dim) = span0;     // set this so we can pass 'spans' to the VolIterator below

            // Compute integrated basis functions in dimension 'dim'
            N[dim] = MatrixX<T>::Zero(1, tensor.nctrl_pts(dim));
            for (int s = span0 - mfa_data.p(dim); s <= span1; s++)
            {
                int ctrl_idx = s;
                // int lower_span = s;                         // knot index of lower bound of basis support
                // int upper_span = s + mfa_data.p(dim) + 1;   // knot index of upper bound of basis support

                // // The support of B_s is [k_start, k_end]
                // T k_start   = mfa_data.tmesh.all_knots[dim][lower_span];
                // T k_end     = mfa_data.tmesh.all_knots[dim][upper_span];
                // T scaling   = (k_end - k_start) / (mfa_data.p(dim)+1);
                // T suma      = 0;
                // T sumb      = 0;

                // // suma = int_0^u0 B_s, so if lower_span > span0, then the support of B_s is
                // // an interval always greater than u0. Thus the integral from 0 to u0 must be 0.
                // if (lower_span > span0)
                // {
                //     suma = 0;
                // }
                // else
                // {
                //     suma = mfa_data.IntBasisFunsHelper(mfa_data.p(dim)+1, dim, u0, ctrl_idx);
                // }

                // // sumb = int_0^u1 B_s, so if upper_span <= span1, then the support of B_s is
                // // an interval always less than u1. Thus the integral from 0 to u0 must be 1, since
                // // IntBasisFunsHelper considers basis functions which are normalized s.t. the area
                // // under each basis function == 1.
                // if (upper_span <= span1)
                // {
                //     sumb = 1;
                // }
                // else
                // {
                //     sumb = mfa_data.IntBasisFunsHelper(mfa_data.p(dim)+1, dim, u1, ctrl_idx);
                // }

                // N[dim](0, ctrl_idx) = scaling * (sumb - suma);

                N[dim](0, ctrl_idx) = mfa_data.IntBasisFun(dim, ctrl_idx, u0, u1, span0, span1, bfi);
            }


            // evluate b-spline with integrated one dimension of integrated basis functions
            VectorXi subvolume = mfa_data.p + VectorXi::Ones(dom_dim);
            subvolume(dim) += span1 - span0;

            VolIterator cp_it(subvolume, spans - mfa_data.p, tensor.nctrl_pts);
            while (!cp_it.done())
            {
                // VectorXi ctrl_idxs = cp_it.idx_dim();
                T coeff = 1;
                for (int l = 0; l < dom_dim; l++)
                {
                    // coeff *= N[l](0, ctrl_idxs(l));
                    coeff *= N[l](0, cp_it.idx_dim(l));
                }

                output += coeff * tensor.ctrl_pts.row(cp_it.cur_iter_full());

                cp_it.incr_iter();
            }

            
        }

        void DefiniteIntegral(  const VectorX<T>&       a,          // start limit of integration (parameter)
                                const VectorX<T>&       b,          // end limit of integration (parameter)
                                VectorX<T>&             output,
                                set<int>                skipDims = set<int>(), // dimensions to skip (treat as subspace integral)
                                bool                    fullDimensional = false)   // if true, do not auto-detect subspace integral
        {
            const TensorProduct<T>& tensor = mfa_data.tmesh.tensor_prods[0]; // TODO hard-coded
            assert(tensor.ctrl_pts.cols() == mfa_data.dim());
            assert(a.size() == b.size() && a.size() == dom_dim);
            assert(output.size() == mfa_data.dim());
            assert((a.array() >= 0.0).all());
            assert((a.array() <= 1.0).all());
            assert((b.array() >= 0.0).all());
            assert((b.array() <= 1.0).all());

            // Determine if we are integrating a subspace
            // DEFAULT: skip a dimension if a(dim) == b(dim)
            if (fullDimensional)
            {
                if (verbose >= 3 && skipDims.size() > 0)
                {
                    fmt::print(stderr, "TRACE: DefiniteIntegral clearing non-trivial skipDims set\n");
                }
                skipDims.clear();
            }
            else  
            {
                // If skipDims was not provided, auto-detect which dimensions to skip
                if (skipDims.size() == 0)
                {
                    for (int i = 0; i < dom_dim; i++)
                    {
                        if (a(i) == b(i))
                            skipDims.insert(i);
                    }
                }
            }
            
            if (verbose >= 2)
            {
                fmt::print(stderr, "DEBUG: DefiniteIntegral skipping dimensions: ");
                if (skipDims.size() == 0)
                {
                    fmt::print(stderr, "NONE");
                }
                else
                {
                    for (auto d : skipDims)
                        fmt::print(stderr, "{} ", d);
                }
                fmt::print(stderr, "\n");
            }
            
            int      local_pt_dim = mfa_data.dim();
            VectorXi spana(dom_dim);
            VectorXi spanb(dom_dim);
            output = VectorX<T>::Zero(local_pt_dim);     // reset output to zero

            // order is p+1, so order of integrated basis fxns is p+2
            BasisFunInfo<T>     bfi(mfa_data.p + VectorXi::Constant(dom_dim, 2));

            for (int i = 0; i < dom_dim; i++)
            {
                spana(i) = mfa_data.tmesh.FindSpan(i, a(i), tensor);
                spanb(i) = mfa_data.tmesh.FindSpan(i, b(i), tensor);
            }

            VolIterator cp_it(spanb - spana + mfa_data.p + VectorXi::Ones(dom_dim), spana - mfa_data.p, tensor.nctrl_pts);
            while (!cp_it.done())
            {
                VectorXi ctrl_idxs = cp_it.idx_dim();
                T coeff = 1;

                for (int l = 0; l < dom_dim; l++)
                {
                    if (skipDims.count(l) == 0)
                    {
                        coeff *= mfa_data.IntBasisFun(l, ctrl_idxs(l), a(l), b(l), spana(l), spanb(l), bfi);  
                    }
                    else
                    {
                        coeff *= mfa_data.OneBasisFun(l, a(l), ctrl_idxs(l));
                    }
                }

                output += coeff * tensor.ctrl_pts.row(cp_it.cur_iter_full());

                cp_it.incr_iter();
            }
        }

        // Creates the shape of an antiderivative of the MFA_Data
        // Antiderivative is taken in one dimension only: 'int_dim'
        // At each point, compute the integral from parameter (0,0,0...) to that point
        void IntegratePointSet( PointSet<T>&            ps,
                                int                     int_dim, // dimension to integrate
                                const TensorProduct<T>& tensor,
                                int                     min_dim,
                                int                     max_dim)
        {
            assert(ps.dom_dim == dom_dim);
            assert(max_dim - min_dim + 1 == tensor.ctrl_pts.cols());

            // order is p+1, so order of integrated basis fxns is p+2
            BasisFunInfo<T>     bfi(mfa_data.p + VectorXi::Constant(dom_dim, 2));
            DecodeInfo<T>       di(mfa_data, VectorXi());
            VectorX<T>          cpt(mfa_data.dim());    // holds integral value for each point
            VectorX<T>          param(dom_dim);
            VectorXi            span(dom_dim);
            T const             a = 0;                  // lower limit of integration
            T                   b = 0;                  // upper limit of integration

            // Compute the definite integral at each point
            for (auto pt_it = ps.begin(), pt_end = ps.end(); pt_it != pt_end; ++pt_it)
            {
                cpt.setZero();
                pt_it.params(param);

                for (int i = 0; i < dom_dim; i++)
                {                        
                    span(i) = mfa_data.tmesh.FindSpan(i, param(i), tensor);

                    if (i != int_dim)
                        mfa_data.OrigBasisFuns(i, param(i), span(i), di.N[i], 0);
                }

                // iterator over all control points touching the box {ZERO} --- {param}
                VolIterator   cp_it(span + VectorXi::Ones(dom_dim), VectorXi::Zero(dom_dim), tensor.nctrl_pts);     
                while (!cp_it.done())
                {
                    T bf_prod = 1; // will hold product of integrated basis functions

                    for (int l = 0; l < dom_dim; l++)
                    {
                        int cp_idx = cp_it.idx_dim(l); // control point index within this dimension (full idx, not subvolume)
                        b = param(l);

                        if (l == int_dim)
                            bf_prod *= mfa_data.IntBasisFun(l, cp_idx, a, b, mfa_data.p(l), span(l), bfi);    
                        else
                            bf_prod *= di.N[l](0, cp_idx);
                    }

                    cpt += bf_prod * tensor.ctrl_pts.row(cp_it.cur_iter_full());

                    cp_it.incr_iter();
                }

                ps.domain.block(pt_it.idx(), min_dim, 1, max_dim - min_dim + 1) = cpt.transpose();

                // print progress
                if (verbose >= 2)
                    if (pt_it.idx() > 0 && ps.npts >= 100 && pt_it.idx() % (ps.npts / 100) == 0)
                        fmt::print(stderr, "\rDEBUG: {:.0f} % decoded (integral)", (T)pt_it.idx() / (T)(ps.npts) * 100);
            }// end loop over decode points
        }

        // decode at a regular grid using saved basis that is computed once by this function
        // and then used to decode all the points in the grid
        void DecodeGrid(MatrixX<T>&         result,         // output
                        int                 min_dim,        // min dimension to decode
                        int                 max_dim,        // max dimension to decode
                        const VectorX<T>&   min_params,     // lower corner of decoding points
                        const VectorX<T>&   max_params,     // upper corner of decoding points
                        const VectorXi&     ndom_pts)       // number of points to decode in each direction
        {

#ifdef MFA_KOKKOS       // kokkos version

            Kokkos::Profiling::pushRegion("InitDecodeGrid");

#endif                  // end kokkos version

            // precompute basis functions
            const VectorXi&     nctrl_pts = mfa_data.tmesh.tensor_prods[0].nctrl_pts;   // reference to control points (assume only one tensor)

            Param<T> full_params(dom_dim, ndom_pts);
            full_params.make_grid_params(min_params, max_params);

            // TODO: Eventually convert "result" into a PointSet and iterate through that,
            //       instead of simply using a naked Param object
            auto& params = full_params.param_grid;

#ifdef MFA_KOKKOS       // kokkos version

            fmt::print(stderr, "KOKKOS execution space: {}\n", ExecutionSpace::name());
            // how many control points per direction is not fixed; we will use just one Kokkos View for NN
            int kdom_dim = mfa_data.dom_dim;
            int max_index=-1;
            // what is the maximum number of control points per direction?
            size_t max_ctrl_size = nctrl_pts.maxCoeff(&max_index);
            size_t max_ndom_size = ndom_pts.maxCoeff(&max_index);

            Kokkos::View<double***> newNN("kNN", max_ndom_size, max_ctrl_size, kdom_dim );

            Kokkos::View<int*> kcs("cs", mfa_data.p.size()); // which should be the same as mfa_data.dom_dim
            Kokkos::View<int*>::HostMirror h_kcs = Kokkos::create_mirror_view(kcs);
            Kokkos::View<int**> kct("ct", tot_iters, mfa_data.p.size()); // tot_iters = prod(mfa.p)
            Kokkos::View<int**>::HostMirror h_kct = Kokkos::create_mirror_view(kct);
            for (size_t k=0; k<mfa_data.p.size(); k++)
            {
                h_kcs(k) = cs[k];
                for (size_t i = 0; i<tot_iters; i++)
                    h_kct(i, k) = ct(i, k);
            }
            Kokkos::deep_copy(kct, h_kct);
            Kokkos::deep_copy(kcs, h_kcs);

            Kokkos::View<int*> strides("strides", kdom_dim);
            Kokkos::View<int*>::HostMirror h_strides = Kokkos::create_mirror_view(strides);
            h_strides[0]=1;
            for (int i=1; i<kdom_dim; i++)
                h_strides[i] = ndom_pts[i-1] * h_strides[i-1]; // for
            Kokkos::deep_copy(strides, h_strides); // this is used to iterate ijk from ntot dom points
            // we should use it in serial too
            // compute basis functions for points to be decoded
            Kokkos::View<int** > span_starts("spans", kdom_dim, max_ndom_size );
            Kokkos::Profiling::popRegion(); // "InitDecodeGrid"
            Kokkos::Profiling::pushRegion("ShapeFunc");

            for (int k = 0; k < mfa_data.dom_dim; k++)
            {
                //auto subk = subview (newNN, k, Kokkos::ALL(), Kokkos::ALL());
                int npk = ndom_pts(k);
                int nctk = nctrl_pts(k);
                int pk = mfa_data.p(k); // degree in direction k
                Kokkos::View<double* > paramk("paramk", npk );
                Kokkos::View<double * >::HostMirror h_paramk = Kokkos::create_mirror_view(paramk);
                for (int i = 0; i < npk; i++)
                    h_paramk(i) = params[k][i];
                Kokkos::deep_copy(paramk, h_paramk);
                // copy also all knots from tmesh.all_knots[k]
                Kokkos::View<double* > lknots("lknots", nctk+pk+1 );
                Kokkos::View<double * >::HostMirror h_lknots = Kokkos::create_mirror_view(lknots);
                for (int i = 0; i < nctk+pk+1; i++)
                    h_lknots(i) =  mfa_data.tmesh.all_knots[k][i];
                Kokkos::deep_copy(lknots, h_lknots);
                Kokkos::parallel_for( "shape_func_precom", npk, KOKKOS_LAMBDA ( const int i )
                {
                    // find span first, and store it for later
                    // binary search
                    int low = pk;
                    int high = nctk;
                    int mid = (low + high) / 2;
                    double u = paramk(i);
                    if ( lknots(nctk) == u )
                    mid = nctk - 1;
                    else
                    {
                        while (u < lknots(mid) || u >= lknots(mid + 1) )
                        {
                            if (u < lknots(mid) )
                                high = mid;
                            else
                                low = mid;
                            mid = (low + high) / 2;
                        }
                    }
                    // mid is now the span
                    span_starts(k,i) = mid - pk;

                    // subview replaces scratch
                    auto subv_scr = Kokkos::subview(newNN, i, Kokkos::make_pair(mid - pk, mid + 1), k );
                    subv_scr(0) = 1.0;
                    T left[MFA_MAXP1];
                    T right[MFA_MAXP1];
                    // fill N
                    for (int j = 1; j <= pk; j++)
                    {
                        // left[j] is u = the jth knot in the correct level to the left of span
                        left[j]  = u - lknots(mid + 1 - j);
                        // right[j] = the jth knot in the correct level to the right of span - u
                        right[j] = lknots(mid + j) - u;

                        T saved = 0.0;
                        for (int r = 0; r < j; r++)
                        {
                            T temp = subv_scr(r) / (right[r + 1] + left[j - r]);
                            subv_scr(r) = saved + right[r + 1] * temp;
                            saved = left[j - r] * temp;
                        }
                        subv_scr(j) = saved;
                    }
                });
            }
            Kokkos::Profiling::popRegion(); // "ShapeFunc"
            Kokkos::Profiling::pushRegion("PrepareDecodeRes");
            // up to here we computed the shape functions, now use them
            // prepare control points view, fill host and copy to device
            // the problem is here, nvar can be more than 1, for geometry for example
            // the view is double dimension
            int nct = mfa_data.tmesh.tensor_prods[0].ctrl_pts.rows(), nvar=mfa_data.tmesh.tensor_prods[0].ctrl_pts.cols();
            Kokkos::View<double*> ctrl_pts_k("ctrlpts", nct );
            auto h_ctrl_pts_k = Kokkos::create_mirror_view(ctrl_pts_k);
            typedef Kokkos::RangePolicy<>  range_policy;
            typedef Kokkos::OpenMP   HostExecSpace;
            typedef Kokkos::RangePolicy<HostExecSpace>    host_range_policy;

            Kokkos::View<int*> strides_patch("strides_patch", mfa_data.dom_dim );
            Kokkos::View<int*>::HostMirror h_strides_patch = Kokkos::create_mirror_view(strides_patch);
            // for each point we know where that span starts, and how big the support is
            // degree + 1
            h_strides_patch(0) = 1;
            for (int k=1; k<kdom_dim; k++)
            {
                h_strides_patch(k) = (mfa_data.p[k-1] + 1) * h_strides_patch( k-1 );
            }

            int nb_internal_iter = h_strides_patch(kdom_dim-1) * (mfa_data.p[kdom_dim-1] + 1) ;
            Kokkos::deep_copy(strides_patch, h_strides_patch);

            int ntot = result.rows();

            Kokkos::View<double*> res_dev("result", ntot );
            auto res_h = Kokkos::create_mirror_view(res_dev);
            Kokkos::Profiling::popRegion(); // "PrepareDecodeRes"

            Kokkos::Profiling::pushRegion("DecodeAtRes");

            for (int iv = 0; iv < nvar; iv++)
            {
                // we could say explicitly: Kokkos::RangePolicy<Kokkos::OpenMP> (0, nct) ! this will happen over host
                Kokkos::parallel_for( "copy_ctrl", host_range_policy(0, nct), KOKKOS_LAMBDA ( const int j )
                {
                    h_ctrl_pts_k(j) = mfa_data.tmesh.tensor_prods[0].ctrl_pts(j,iv);
                }
                );
                // and then copy to device
                Kokkos::deep_copy(ctrl_pts_k, h_ctrl_pts_k);
                Kokkos::parallel_for( "decode_resol", ntot, KOKKOS_LAMBDA ( const int i )
                {
                    int leftover=i;
                    int ctrl_idx = 0;
                    double value = 0; // this will accumulate (one variable now)
                    int ij_grid[7]; // could be just smaller; 7 is max dim for Kokkos anyway
                    int span_st[7];
                    int ij_patch[7];

                    for (int k=kdom_dim-1; k>=0; k--)
                    {
                        ij_grid[k] = (int)(leftover/strides(k));
                        leftover -= strides(k)*ij_grid[k] ;
                    }

                    for (int k=0; k<kdom_dim; k++)
                    {
                        span_st[k] = span_starts(k, ij_grid[k]);
                        ctrl_idx += (span_st[k]+kct(0,k))*kcs(k);
                    }

                    // now we need more loops, in all direction, for local patch, size
                    // ksupp is p+1 in each direction

                    for (int j=0; j<nb_internal_iter; j++)
                    {
                        int leftj = j;
                        for (int k=kdom_dim-1; k>=0; k--)
                        {
                            ij_patch[k] = (int)(leftj/strides_patch(k));
                            leftj -= strides_patch(k)*ij_patch[k] ;
                        }
                        // vijk will be (0,0), (1,0), ..., (4,0), (0,1),..
                        // role of coordinates in the patch
                        int ctrl_idx_it = ctrl_idx;
                        for (int k=0; k<kdom_dim; k++)
                            ctrl_idx_it += kct(j,k) * kcs(k);
                        double ctrl = ctrl_pts_k(ctrl_idx_it);

                        for (int k=0; k<kdom_dim; k++)
                            ctrl *= newNN( ij_grid[k] , span_st[k] + ij_patch[k], k );

                        value += ctrl;
                    }
                    res_dev(i) = value;
                }
                );
                Kokkos::Profiling::pushRegion("copyBack");
                Kokkos::deep_copy(res_h, res_dev);
                for (int j=0; j<ntot; j++)
                    result(j, min_dim + iv) = res_h(j);
                Kokkos::Profiling::popRegion(); // "copyBack"
            }
            Kokkos::Profiling::popRegion(); // "DecodeAtRes"


#else       // end kokkos version

#if !defined(MFA_TMESH) && !defined(MFA_OVERLAYS)   // original version for one tensor product

            // precompute basis functions for points to be decoded
            vector<MatrixX<T>>  NN(mfa_data.dom_dim);
            for (int k = 0; k < mfa_data.dom_dim; k++)
                NN[k] = MatrixX<T>::Zero(ndom_pts(k), nctrl_pts(k));

            for (int k = 0; k < mfa_data.dom_dim; k++)
            {
                for (int i = 0; i < ndom_pts(k); i++)
                {
                    int span = mfa_data.tmesh.FindSpan(k, params[k][i], nctrl_pts(k));
                    mfa_data.OrigBasisFuns(k, params[k][i], span, NN[k], i);
                }
            }
#endif              // end one tensor product

#endif              // end serial version

            VectorXi    derivs;                             // do not use derivatives yet, pass size 0
            VolIterator vol_it(ndom_pts);

#ifdef MFA_SERIAL   // serial version

            if (verbose >= 2)
                fmt::print(stderr, "DEBUG: DecodeGrid: serial version\n");

            fmt::print(stderr, " ->DecodeGrid: var_dim={}\n", var_dim);

            DecodeInfo<T>   decode_info(mfa_data, derivs);  // reusable decode point info for calling VolPt repeatedly
            FastDecodeInfo<T> fdi(*this);                   // reusable buffer space for FastVolPt, FastVolPtGrid, FastGrad
            VectorX<T>      cpt(mfa_data.tmesh.tensor_prods[0].ctrl_pts.cols());                      // evaluated point
            VectorX<T>      param(mfa_data.dom_dim);       // parameters for one point
            VectorXi        ijk(mfa_data.dom_dim);          // multidim index in grid

            while (!vol_it.done())
            {
                int j = (int) vol_it.cur_iter();
                for (auto i = 0; i < mfa_data.dom_dim; i++)
                {
                    ijk[i] = vol_it.idx_dim(i);             // index along direction i in grid
                    param(i) = params[i][ijk[i]];
                }

#if defined(MFA_TMESH) || defined(MFA_OVERLAYS)    // tmesh/overlays version

                VolPt_tmesh(param, cpt, false);

#else               // original version for one tensor product

                if (var_dim == 1)   // todo: try to find a way to remove this if statement eventually 
                {
                    // FastVolPtGrid(ijk, param, cpt, fdi, mfa_data.tmesh.tensor_prods[0], NN);
                    FastVolPt(param, cpt, fdi, mfa_data.tmesh.tensor_prods[0]);
                }
                else
                {
                    VolPt_saved_basis_grid(ijk, param, cpt, decode_info, mfa_data.tmesh.tensor_prods[0], NN);
                }

#endif

                vol_it.incr_iter();
                result.block(j, min_dim, 1, max_dim - min_dim + 1) = cpt.transpose();
            }
#endif      // end serial version

#ifdef MFA_TBB      // TBB version

            // thread-local objects
            // ref: https://www.threadingbuildingblocks.org/tutorial-intel-tbb-thread-local-storage
            enumerable_thread_specific<DecodeInfo<T>>   thread_decode_info(mfa_data, derivs);
            enumerable_thread_specific<VectorXi>        thread_ijk(mfa_data.dom_dim);              // multidim index in grid
            enumerable_thread_specific<VectorX<T>>      thread_cpt(mfa_data.tmesh.tensor_prods[0].ctrl_pts.cols());                      // evaluated point
            enumerable_thread_specific<VectorX<T>>      thread_param(mfa_data.p.size());           // parameters for one point

            parallel_for (size_t(0), (size_t)vol_it.tot_iters(), [&] (size_t j)
            {
                vol_it.idx_ijk(j, thread_ijk.local());
                for (auto i = 0; i < mfa_data.dom_dim; i++)
                    thread_param.local()(i)    = params[i][thread_ijk.local()[i]];

#if defined(MFA_TMESH) || defined(MFA_OVERLAYS)    // tmesh/overlays version

                VolPt_tmesh(thread_param.local(), thread_cpt.local());

#else               // original version for one tensor product

                VolPt_saved_basis_grid(thread_ijk.local(), thread_param.local(), thread_cpt.local(), thread_decode_info.local(), mfa_data.tmesh.tensor_prods[0], NN);

#endif

                result.block(j, min_dim, 1, max_dim - min_dim + 1) = thread_cpt.local().transpose();
            });

#endif      // end TBB version

        }

#if defined(MFA_TMESH)

        // decode a point in the t-mesh
        // TODO: no derivatives as yet
        // TODO: weighs all dims, whereas other versions of VolPt have a choice of all dims or only last dim
        // TODO: need a tensor product locating structure to quickly locate the tensor product containing param
        void VolPt_tmesh(const VectorX<T>&      param,      // parameters of point to decode
                         VectorX<T>&            out_pt,     // (output) point, allocated by caller
                         bool                   timing = false) // collect timing data for debugging
        {
            // debug
            double t0, t1, t2;
            if (timing)
                t0 = MPI_Wtime();

            // typing shortcuts
            auto& dom_dim   = mfa_data.dom_dim;
            auto& tmesh     = mfa_data.tmesh;
            auto& all_knots = tmesh.all_knots;
            auto& p         = mfa_data.p;

            // init
            out_pt = VectorX<T>::Zero(out_pt.size());
            T B_sum = 0.0;                                                          // sum of multidim basis function products
            T w_sum = 0.0;                                                          // sum of control point weights
                                                                                    //
            // compute range of anchors covering decoded point
            // TODO: need a tensor product locating structure to quickly locate the tensor product containing param
            // current passing tensor 0 as a seed for the search
            vector<vector<KnotIdx>> anchors(dom_dim);                               // (global) anchors of local support of param point
            TensorIdx found_idx = tmesh.anchors(param, 0, anchors);                 // 0 is the seed for searching for the correct tensor TODO

            // (global) extents of original anchors expanded for adjacent tensors
            vector<vector<KnotIdx>> anchor_extents(dom_dim);
            bool changed = tmesh.expand_anchors(anchors, found_idx, anchor_extents);

            // debug
//             if (fabs(param(0) - 0.40506) < 0.001 && param(1) == 0)
//             {
//                 fmt::print(stderr, "VolPt_tmesh: param [{}, {}], anchor_extents[0] [{}] anchor_extents[1][{}] found_idx {}\n",
//                         param(0), param(1), fmt::join(anchor_extents[0], ","), fmt::join(anchor_extents[1], ","), found_idx);
//             }

            // check anchor extents for global edges
            for (auto i = 0; i < dom_dim; i++)
            {
                if (anchor_extents[i][0] < (p(i) + 1) / 2)
                    anchor_extents[i][0] = (p(i) + 1) / 2;

                if (anchor_extents[i][1] >= all_knots[i].size() - (p(i) + 1) / 2)
                    anchor_extents[i][1] = all_knots[i].size() - (p(i) + 1) / 2 - 1;
            }

            // debug
            if (timing)
            {
                decode_times.anchors_extents += (MPI_Wtime() - t0);
                t1 = MPI_Wtime();
            }

            for (auto k = 0; k < tmesh.tensor_prods.size(); k++)                    // for all tensor products
            {
                const TensorProduct<T>& t = tmesh.tensor_prods[k];

                // skip entire tensor if knot mins, maxs are too far away from decoded point
                // TODO: change this logic to check entire box of anchors, all sides, not just diagonal corners
                bool skip = false;
                for (auto j = 0; j < dom_dim; j++)
                {
                    if (p(j) % 2 == 0 && t.knot_maxs[j] <= anchor_extents[j].front() ||
                        p(j) % 2 == 1 && t.knot_maxs[j] <  anchor_extents[j].front() ||
                        t.knot_mins[j] > anchor_extents[j].back())
                    {
                        skip = true;
                        break;
                    }
                }
                if (skip)
                    continue;

                // debug
                if (timing)
                    t2 = MPI_Wtime();

                // iterate over only the relevant control points

                vector<KnotIdx> min_anchor(dom_dim);                                // in global index space
                vector<KnotIdx> max_anchor(dom_dim);                                // in global index space
                VectorXi        sub_starts(dom_dim);
                VectorXi        sub_ends(dom_dim);
                VectorXi        sub_sizes(dom_dim);
                VectorXi        ijk(dom_dim);                                       // multidim index of current control point
                for (auto i = 0; i < dom_dim; i++)
                {
                    // min_anchor
                    min_anchor[i]   = t.knot_mins[i] > anchor_extents[i][0] ? t.knot_mins[i] : anchor_extents[i][0];
                    if (t.knot_mins[i] == 0 && min_anchor[i] < (p(i) + 1) / 2)
                        min_anchor[i] = (p(i) + 1) / 2;

                    // max_anchor
                    if (p(i) % 2 == 0)
                    {
                        max_anchor[i] = t.knot_maxs[i] - 1 < anchor_extents[i][1] ? t.knot_maxs[i] - 1 : anchor_extents[i][1];
                        if (t.knot_maxs[i] == all_knots[i].size() - 1 && max_anchor[i] >= all_knots[i].size() - (p(i) + 1) / 2 - 1)
                            max_anchor[i] = all_knots[i].size() - (p(i) + 1) / 2 - 2;
                    }
                    else
                    {
                        max_anchor[i] = t.knot_maxs[i] < anchor_extents[i][1] ? t.knot_maxs[i] : anchor_extents[i][1];
                        if (t.knot_maxs[i] == all_knots[i].size() - 1 && max_anchor[i] >= all_knots[i].size() - (p(i) + 1) / 2)
                            max_anchor[i] = all_knots[i].size() - (p(i) + 1) / 2 - 1;
                    }
                }

                // debug
//                 if (k == 2)
//                 {
//                     fmt::print(stderr, "VolPt_tmesh: param [{}, {}], min_anchor [{}] max_anchor [{}]\n",
//                             param(0), param(1), fmt::join(min_anchor, ","), fmt::join(max_anchor, ","));
//                     fmt::print(stderr, "VolPt_tmesh: param [{}, {}], anchors[0] [{}] anchors[1][{}]\n",
//                             param(0), param(1), fmt::join(anchors[0], ","), fmt::join(anchors[1], ","));
//                     fmt::print(stderr, "VolPt_tmesh: param [{}, {}]\n", param(0), param(1));
//                 }

                sub_starts  = tmesh.anchor_ctrl_pt_ijk(t, min_anchor, false);        // local to the tensor
                sub_ends    = tmesh.anchor_ctrl_pt_ijk(t, max_anchor, false);        // local to the tensor
                for (auto i = 0; i < dom_dim; i++)
                {
                    // it's possible to ask for an anchor not in the tensor, in which case clamp the sub_ends
                    if (sub_ends(i) >= t.nctrl_pts(i))
                        sub_ends(i) = t.nctrl_pts(i) - 1;
                    sub_sizes(i) = sub_ends(i) - sub_starts(i) + 1;
                }

                VolIterator vol_iterator1(sub_sizes, sub_starts, t.nctrl_pts);      // iterator over control points in the current tensor
                vector<KnotIdx> ctrl_anchor(dom_dim);                               // anchor of control point in (global, ie, over all tensors) index space
                vector<vector<KnotIdx>> local_knot_idxs(dom_dim);                   // local knot vectors in index space

                while (!vol_iterator1.done())                                       // for all control points in the tensor
                {
                    // get anchor of the current control point
                    vol_iterator1.idx_ijk(vol_iterator1.cur_iter(), ijk);
                    tmesh.ctrl_pt_anchor(t, ijk, ctrl_anchor);
                    size_t idx = vol_iterator1.ijk_idx(ijk);

                    // skip odd degree duplicated control points, indicated by invalid weight
                    if (t.weights(idx) == MFA_NAW)
                    {
                        vol_iterator1.incr_iter();
                        continue;
                    }

                    // intersect tmesh lines to get local knot indices in all directions
                    tmesh.knot_intersections(ctrl_anchor, k, local_knot_idxs);

                    // compute product of basis functions in each dimension
                    T B = 1.0;                                                      // product of basis function values in each dimension
                    for (auto i = 0; i < dom_dim; i++)
                    {
                        vector<T> local_knots(p(i) + 2);                            // local knot vector for current dim in parameter space
                        for (auto n = 0; n < local_knot_idxs[i].size(); n++)
                            local_knots[n] = tmesh.all_knots[i][local_knot_idxs[i][n]];

                        B *= mfa_data.OneBasisFun(i, param(i), local_knots);

                        // debug
//                         if (fabs(param(0) - .4683) < .001 && param(1) == 1)
//                             fmt::print(stderr, "VolPt_tmesh: B = {}, dim {} param[{}] {} local_knots [{}]\n",
//                                     B, i, i, param(i), fmt::join(local_knots, ","));
                    }

                    // compute the point
                    out_pt += B * t.ctrl_pts.row(idx) * t.weights(idx);
                    B_sum  += B * t.weights(idx);

                    vol_iterator1.incr_iter();                                      // must increment volume iterator at the bottom of the loop


                }       // control points in the tensor

                // debug
                if (timing)
                    decode_times.ctrl_pts += (MPI_Wtime() - t2);

            }       // tensors

            // divide by sum of weighted basis functions to make a partition of unity
            if (B_sum > 0.0)
                out_pt /= B_sum;
            else
                fmt::print(stderr, "WARNING: VolPt_tmesh(): B_sum = 0 when decoding param: [{}]\n", fmt::join(param, " "));

            // debug
            if (timing)
            {
                decode_times.tensors += (MPI_Wtime() - t1);
                decode_times.volpt_tmesh += (MPI_Wtime() - t0);
            }
        }


#elif defined(MFA_OVERLAYS)

        // decode a point in the t-mesh (overlays version)
        // for now selects the deepest level tensor (highest resolution) containing the point
        // TODO: later select a desired level
        // TODO: no derivatives as yet
        // TODO: weighs all dims, whereas other versions of VolPt have a choice of all dims or only last dim
        void VolPt_tmesh(const VectorX<T>&      param,      // parameters of point to decode
                         VectorX<T>&            out_pt,     // (output) point, allocated by caller
                         bool                   timing = false) // collect timing data for debugging
        {
            // debug
            double t0, t1, t2;
            if (timing)
                t0 = MPI_Wtime();

            // typing shortcuts
            auto& dom_dim   = mfa_data.dom_dim;
            auto& tmesh     = mfa_data.tmesh;
            auto& all_knots = tmesh.all_knots;
            auto& p         = mfa_data.p;

            // init
            out_pt = VectorX<T>::Zero(out_pt.size());
            T B_sum = 0.0;                                                          // sum of multidim basis function products
            T w_sum = 0.0;                                                          // sum of control point weights
                                                                                    //
            // the control points of each tensor that can contribute at param are chosen from the tensor's own knots
            // (TensorCtrlRange), and each control point is used only by the tensor that owns its anchor (OwnsAnchor)

            // debug
            if (timing)
            {
                decode_times.anchors_extents += (MPI_Wtime() - t0);
                t1 = MPI_Wtime();
            }

            // sum the contributions of all owned control points with support at param
            TmeshCtrlPts(param, [&](TensorIdx k, size_t idx, T B)
            {
                const TensorProduct<T>& t = tmesh.tensor_prods[k];
                out_pt += B * t.ctrl_pts.row(idx) * t.weights(idx);
                B_sum  += B * t.weights(idx);
            });

            // divide by sum of weighted basis functions to make a partition of unity
            if (B_sum > 0.0)
                out_pt /= B_sum;
            else
                fmt::print(stderr, "WARNING: VolPt_tmesh(): B_sum = 0 when decoding param: [{}]\n", fmt::join(param, " "));

            // debug
            if (timing)
            {
                decode_times.tensors += (MPI_Wtime() - t1);
                decode_times.volpt_tmesh += (MPI_Wtime() - t0);
            }
        }

        // whether tensor t_idx owns the control point with the given anchor, ie, is the deepest tensor containing the anchor
        // (last tensor in the knot->tensors hash map, which lists tensors in increasing depth)
        //
        // a parent tensor keeps its control points after children are added, so an anchor inside a child can have a
        // control point in both the parent and the child. Both have the same local knot vector (knot_intersections depends
        // only on the anchor and the t-mesh), ie, the same blending function, so including both counts that blending
        // function twice with different control points. The decoded point is then a blend of the stale parent control
        // point and the child control point, and the sum of the basis functions is not 1. The child solve
        // (LocalSolveOverlaysConstraints) already uses only the owned control points of ancestors as constraints, so
        // the decoder must use the same rule to evaluate the basis the child was fit with.
        bool OwnsAnchor(
                TensorIdx               t_idx,
                const vector<KnotIdx>&  anchor) const
        {
            TensorIdx owner;
            if (!mfa_data.tmesh.lookup_deepest_tensor(anchor, owner))
                return true;                                                        // not hashed (should not happen): keep
            return owner == t_idx;
        }

        // returns the decode cache if it matches the current t-mesh, otherwise nullptr (caller computes uncached)
        // initializes the cache on first call
        TmeshDecodeCache* ValidTmeshCache() const
        {
            auto& tmesh = mfa_data.tmesh;
            auto& tc    = *tmesh_cache;

            std::call_once(tc.init, [&]()
            {
                size_t ntensors = tmesh.tensor_prods.size();
                tc.nknots.resize(dom_dim);
                for (auto i = 0; i < dom_dim; i++)
                    tc.nknots[i] = tmesh.all_knots[i].size();
                tc.koff.resize(dom_dim);
                tc.kstride = 0;
                for (auto i = 0; i < dom_dim; i++)
                {
                    tc.koff[i]  =  tc.kstride;
                    tc.kstride  += mfa_data.p(i) + 2;
                }
                tc.knot_mins.resize(ntensors);
                tc.knot_maxs.resize(ntensors);
                tc.nctrl_pts.resize(ntensors);
                tc.t_ofst.resize(ntensors + 1);
                tc.t_ofst[0] = 0;
                for (auto k = 0; k < ntensors; k++)
                {
                    auto& t         = tmesh.tensor_prods[k];
                    tc.knot_mins[k] = t.knot_mins;
                    tc.knot_maxs[k] = t.knot_maxs;
                    tc.nctrl_pts[k] = t.nctrl_pts;
                    tc.t_ofst[k + 1] = tc.t_ofst[k] + t.nctrl_pts.prod();
                }
                size_t nctrl = tc.t_ofst[ntensors];
                tc.state.reset(new std::atomic<unsigned char>[nctrl]);
                for (size_t j = 0; j < nctrl; j++)
                    tc.state[j].store(0, std::memory_order_relaxed);
                tc.knots.reset(new T[nctrl * tc.kstride]);
                tc.usable = true;
            });

            // validate the snapshot against the current t-mesh
            if (!tc.usable || tc.knot_mins.size() != tmesh.tensor_prods.size())
                return nullptr;
            for (auto i = 0; i < dom_dim; i++)
                if (tc.nknots[i] != tmesh.all_knots[i].size())
                    return nullptr;
            for (auto k = 0; k < tmesh.tensor_prods.size(); k++)
            {
                auto& t = tmesh.tensor_prods[k];
                if (t.knot_mins != tc.knot_mins[k] || t.knot_maxs != tc.knot_maxs[k] || t.nctrl_pts != tc.nctrl_pts[k])
                    return nullptr;
            }
            return &tc;
        }

        // calls f(tensor idx, ctrl pt idx, B) for every control point that is owned by its tensor and whose tensor
        // range (TensorCtrlRange) contains param, where B is the (unweighted) product of the basis functions at param
        // (B can be 0). Tensors and control points are visited in a fixed order (tensors in increasing index, control
        // points with dim 0 varying fastest), so sums accumulated by f are reproducible.
        // shared by VolPt_tmesh and VolPt_tmesh_contribs so that both use exactly the same control points and basis
        //
        // the ownership flag and local knot values of each control point depend only on the t-mesh structure; they
        // are cached (ValidTmeshCache) and computed on first use. The uncached path computes the same values.
        template <typename F>
        void TmeshCtrlPts(
                const VectorX<T>&       param,                                      // parameters of point to decode
                F&&                     f) const                                    // callback f(TensorIdx, size_t, T)
        {
            auto& tmesh     = mfa_data.tmesh;
            auto& all_knots = tmesh.all_knots;
            auto& p         = mfa_data.p;

            // per-thread scratch space, reused across calls (no allocation once sized)
            thread_local TmeshDecodeScratch s;
            s.anchor.resize(dom_dim);
            s.sub_starts.resize(dom_dim);
            s.sub_ends.resize(dom_dim);
            s.ijk.resize(dom_dim);
            int kstride = 0;
            int pmax    = 0;
            for (auto i = 0; i < dom_dim; i++)
            {
                kstride += p(i) + 2;
                pmax    =  std::max(pmax, (int)p(i));
            }
            s.knots.resize(kstride);
            s.N.resize(pmax + 1);

            TmeshDecodeCache* tc = ValidTmeshCache();

            // computes ownership and local knot values of control point (k, ijk) into knots; returns ownership
            auto compute = [&](TensorIdx k, const TensorProduct<T>& t, T* knots) -> bool
            {
                tmesh.ctrl_pt_anchor(t, s.ijk, s.anchor);
                if (!OwnsAnchor(k, s.anchor))
                    return false;
                tmesh.knot_intersections(s.anchor, s.local_knot_idxs);
                for (auto i = 0, ofst = 0; i < dom_dim; ofst += p(i) + 2, i++)
                    for (auto n = 0; n < p(i) + 2; n++)
                        knots[ofst + n] = all_knots[i][s.local_knot_idxs[i][n]];
                return true;
            };

            for (auto k = 0; k < tmesh.tensor_prods.size(); k++)                    // for all tensor products
            {
                const TensorProduct<T>& t = tmesh.tensor_prods[k];

                // range of control points of the tensor whose basis functions can be nonzero at param
                if (!TensorCtrlRange(t, param, s.sub_starts, s.sub_ends))
                    continue;

                // iterate over the range, dim 0 fastest (same order as VolIterator)
                s.ijk = s.sub_starts;
                while (true)
                {
                    size_t idx      = 0;
                    size_t stride   = 1;
                    for (auto i = 0; i < dom_dim; i++)
                    {
                        idx     += s.ijk(i) * stride;
                        stride  *= t.nctrl_pts(i);
                    }

                    // ownership and local knots, from the cache if possible
                    const T*    knots = nullptr;
                    bool        owned;
                    if (tc)
                    {
                        size_t                      j       = tc->t_ofst[k] + idx;
                        std::atomic<unsigned char>& state   = tc->state[j];
                        T*                          cknots  = &tc->knots[j * kstride];
                        unsigned char               st      = state.load(std::memory_order_acquire);
                        if (st >= 2)                                                // cached
                        {
                            owned = (st == 2);
                            knots = cknots;
                        }
                        else
                        {
                            unsigned char expected = 0;
                            if (st == 0 && state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel))
                            {
                                owned = compute(k, t, cknots);                      // this thread fills the entry
                                state.store(owned ? 2 : 3, std::memory_order_release);
                                knots = cknots;
                            }
                            else                                                    // being filled by another thread
                            {
                                owned = compute(k, t, s.knots.data());
                                knots = s.knots.data();
                            }
                        }
                    }
                    else
                    {
                        owned = compute(k, t, s.knots.data());
                        knots = s.knots.data();
                    }

                    if (owned)
                    {
                        // product of basis functions in each dimension
                        T B = 1.0;
                        for (auto i = 0, ofst = 0; i < dom_dim; ofst += p(i) + 2, i++)
                            B *= mfa_data.OneBasisFun(i, param(i), knots + ofst, s.N.data());
                        f((TensorIdx)k, idx, B);
                    }

                    // next control point in the range
                    int i = 0;
                    for (; i < dom_dim; i++)
                    {
                        if (s.ijk(i) < s.sub_ends(i))
                        {
                            s.ijk(i)++;
                            break;
                        }
                        s.ijk(i) = s.sub_starts(i);
                    }
                    if (i == dom_dim)
                        break;
                }       // control points in the tensor
            }       // tensors
        }

        // range of control points of tensor t (local multidim indices) whose basis functions can be nonzero at param
        // computed only from param and the knots of t (and of tensor 0), so it does not depend on knots inserted by
        // unrelated tensors (replaces the anchor extents, which are widened by a fixed number of global knot indices and
        // therefore shrink in parameter space whenever any other tensor inserts knots, dropping control points with
        // nonzero support)
        //
        // inside t, all knots of t are t-mesh lines, so the local knot vector of anchor a (local knot index of t) lies
        // within [kidx[a - h_lo], kidx[a + h_hi]] (odd p: anchor on a knot, h_lo = h_hi = (p + 1) / 2;
        // even p: anchor at the start of a span, h_lo = p / 2, h_hi = p / 2 + 1); deeper tensors only add lines and
        // shrink supports. The result is a superset: control points in the range without support at param evaluate to 0.
        // Checked against a full scan of all control points on psinc3/4 q2/q3 and (sampled) s3d2d q2/q3: no misses.
        // returns false if no control point of t can be nonzero at param
        bool TensorCtrlRange(
                const TensorProduct<T>& t,
                const VectorX<T>&       param,
                VectorXi&               sub_starts,                                 // (output) first control point in each dim
                VectorXi&               sub_ends) const                             // (output) last control point in each dim
        {
            auto& dom_dim   = mfa_data.dom_dim;
            auto& all_knots = mfa_data.tmesh.all_knots;
            auto& p         = mfa_data.p;
            auto& t0        = mfa_data.tmesh.tensor_prods[0];

            for (auto i = 0; i < dom_dim; i++)
            {
                int start, end;
                if (!TensorCtrlRangeDim(t, i, param(i), start, end))
                    return false;
                sub_starts(i)   = start;
                sub_ends(i)     = end;
            }
            return true;
        }

        // one dimension of TensorCtrlRange: depends only on the param in dim i
        // returns false if no control point of t can be nonzero at param in dim i
        bool TensorCtrlRangeDim(
                const TensorProduct<T>& t,
                int                     i,                                          // dimension
                T                       u,                                          // param in dim i
                int&                    start,                                      // (output) first control point in dim i
                int&                    end) const                                  // (output) last control point in dim i
        {
            auto& all_knots = mfa_data.tmesh.all_knots;
            auto& p         = mfa_data.p;
            auto& t0        = mfa_data.tmesh.tensor_prods[0];

            auto& kidx  = t.knot_idxs[i];                                           // knots of t (global indices, sorted)
            int last    = kidx.size() - 1;
            int off     = t.knot_mins[i] == 0 ? (p(i) + 1) / 2 : 0;                 // skipped anchors at global min edge
            int h_lo    = p(i) % 2 ? (p(i) + 1) / 2 : p(i) / 2;                     // support half-widths in knots of t
            int h_hi    = p(i) % 2 ? (p(i) + 1) / 2 : p(i) / 2 + 1;

            // reject if param is beyond the support of all control points of t
            // outside t, the knot lines of tensor 0 (covers the domain) are always present, so supports of control
            // points of t extend at most m knots of tensor 0 beyond the edges of t (m = h_hi + 1, conservative)
            if (t.level > 0)
            {
                int m       = p(i) / 2 + 2;
                auto& k0    = t0.knot_idxs[i];
                T lo_edge   = all_knots[i][kidx[0]];
                T hi_edge   = all_knots[i][kidx[last]];
                if (u < lo_edge)
                {
                    // first knot of tensor 0 >= lo_edge, then back m
                    long j = std::lower_bound(k0.begin(), k0.end(), lo_edge,
                            [&](KnotIdx a, T v) { return all_knots[i][a] < v; }) - k0.begin();
                    j = std::max(0L, j - m);
                    if (u < all_knots[i][k0[j]])
                        return false;
                }
                if (u > hi_edge)
                {
                    // last knot of tensor 0 <= hi_edge, then forward m
                    long j = std::upper_bound(k0.begin(), k0.end(), hi_edge,
                            [&](T v, KnotIdx a) { return v < all_knots[i][a]; }) - k0.begin() - 1;
                    j = std::min((long)k0.size() - 1, j + m);
                    if (u > all_knots[i][k0[j]])
                        return false;
                }
            }

            // window of anchors (local knot indices of t) whose support can contain param
            int a_min, a_max;
            if (u < all_knots[i][kidx[0]])                                          // below t: anchors near min edge
            {
                a_min = 0;
                a_max = h_lo - 1;
            }
            else if (u > all_knots[i][kidx[last]])                                  // above t: anchors near max edge
            {
                a_min = last - h_hi + 1;
                a_max = last;
            }
            else
            {
                // span [kidx[c], kidx[c + 1]] containing param (binary search, clamped to t)
                int lo = 0, hi = last;
                while (hi - lo > 1)
                {
                    int mid = (lo + hi) / 2;
                    if (all_knots[i][kidx[mid]] <= u)
                        lo = mid;
                    else
                        hi = mid;
                }
                int c = std::min(lo, last - 1);
                if (u == all_knots[i][kidx[c]] && c > 0)                            // on a knot: include span to the left
                    a_min = c - h_hi;
                else
                    a_min = c - h_hi + 1;
                a_max = c + h_lo;
            }

            // anchors to control point indices, clamped to t
            start   = std::max(0, a_min - off);
            end     = std::min((int)t.nctrl_pts(i) - 1, a_max - off);
            return start <= end;
        }

#ifdef MFA_DECODE_BOX

        // state for decoding all input points in a box of input point indices (see MFA_DECODE_BOX in mfa.hpp)
        // per-dim control point ranges, control point ownership and local knots, and 1-d basis function values are
        // computed once per box (basis values lazily) instead of once per point
        // one instance per thread
        struct TmeshBox
        {
            bool                    usable = false;
            VectorXi                starts;         // first input point index of the box in each dim
            VectorXi                npts;           // number of input points of the box in each dim
            vector<int>             pofst;          // offset of dim i in per-point-index arrays
            int                     npsum = 0;      // sum of npts
            int                     kstride = 0;    // number of local knot values per control point

            // per tensor, per dim, per point index: control point range (rvalid = 0 means no control point)
            vector<char>            rvalid;         // [k * npsum + pofst[i] + pi]
            vector<int>             rstart, rend;

            // per tensor: box of control points touched by any point of the box, and offset of its first slot
            vector<VectorXi>        bmin, bsize;
            vector<size_t>          sofst;

            // per slot (control point in a tensor box)
            vector<unsigned char>   sstate;         // 0: not yet computed, 1: owned, 2: not owned
            vector<T>               sknots;         // local knot values [slot * kstride + koff[i] + n]
            vector<T>               tab;            // basis values [slot * npsum + pofst[i] + pi]
            vector<char>            tset;           // whether tab entry is computed

            // scratch
            vector<KnotIdx>         anchor;
            vector<vector<KnotIdx>> local_knot_idxs;
            vector<T>               N;
            VectorXi                ijk;
        };

        // sets up box decoding for the input points [starts, starts + npts) with parameters param_grid
        // falls back to VolPt_tmesh (usable = false) if the decode cache is not valid or the box is too large
        void TmeshBoxSetup(
                TmeshBox&                   b,
                const vector<vector<T>>&    param_grid,
                const VectorXi&             starts,
                const VectorXi&             npts) const
        {
            auto& tmesh     = mfa_data.tmesh;
            auto& p         = mfa_data.p;
            size_t ntensors = tmesh.tensor_prods.size();

            b.usable = false;
            if (!ValidTmeshCache())
                return;

            b.starts    = starts;
            b.npts      = npts;
            b.pofst.resize(dom_dim);
            b.npsum     = 0;
            b.kstride   = 0;
            int pmax    = 0;
            for (auto i = 0; i < dom_dim; i++)
            {
                b.pofst[i]  =  b.npsum;
                b.npsum     += npts(i);
                b.kstride   += p(i) + 2;
                pmax        =  std::max(pmax, (int)p(i));
            }
            b.N.resize(pmax + 1);
            b.anchor.resize(dom_dim);
            b.ijk.resize(dom_dim);

            b.rvalid.resize(ntensors * b.npsum);
            b.rstart.resize(ntensors * b.npsum);
            b.rend.resize(ntensors * b.npsum);
            b.bmin.resize(ntensors);
            b.bsize.resize(ntensors);
            b.sofst.resize(ntensors + 1);
            b.sofst[0] = 0;

            for (auto k = 0; k < ntensors; k++)
            {
                const TensorProduct<T>& t = tmesh.tensor_prods[k];
                b.bmin[k].resize(dom_dim);
                b.bsize[k].resize(dom_dim);
                size_t nslots = 1;
                for (auto i = 0; i < dom_dim; i++)
                {
                    int lo = std::numeric_limits<int>::max(), hi = -1;
                    for (auto pi = 0; pi < npts(i); pi++)
                    {
                        size_t r = k * b.npsum + b.pofst[i] + pi;
                        int s, e;
                        b.rvalid[r] = TensorCtrlRangeDim(t, i, param_grid[i][starts(i) + pi], s, e);
                        b.rstart[r] = s;
                        b.rend[r]   = e;
                        if (b.rvalid[r])
                        {
                            lo = std::min(lo, s);
                            hi = std::max(hi, e);
                        }
                    }
                    nslots *= hi < lo ? 0 : hi - lo + 1;
                    b.bmin[k](i)    = hi < lo ? 0 : lo;
                    b.bsize[k](i)   = hi < lo ? 0 : hi - lo + 1;
                }
                b.sofst[k + 1] = b.sofst[k] + nslots;
            }

            size_t nslots = b.sofst[ntensors];
            if (nslots * b.npsum > (1 << 21))                                       // box too large: decode per point
                return;

            b.sstate.assign(nslots, 0);
            b.sknots.resize(nslots * b.kstride);
            b.tab.resize(nslots * b.npsum);
            b.tset.assign(nslots * b.npsum, 0);
            b.usable = true;
        }

        // same result as VolPt_tmesh(param, out_pt) for the input point param_ijk in the box set up by TmeshBoxSetup,
        // where param = param_grid[i][param_ijk(i)] (same control points, same order, same arithmetic)
        void VolPt_tmesh_box(
                TmeshBox&               b,
                const VectorXi&         param_ijk,                                  // input point index
                const VectorX<T>&       param,                                      // parameters of the input point
                VectorX<T>&             out_pt)                                     // (output) point, allocated by caller
        {
            if (!b.usable)
            {
                VolPt_tmesh(param, out_pt);
                return;
            }

            auto& tmesh     = mfa_data.tmesh;
            auto& all_knots = tmesh.all_knots;
            auto& p         = mfa_data.p;
            TmeshDecodeCache* tc = tmesh_cache.get();                               // validated in TmeshBoxSetup

            out_pt = VectorX<T>::Zero(out_pt.size());
            T B_sum = 0.0;

            for (auto k = 0; k < tmesh.tensor_prods.size(); k++)                    // for all tensor products
            {
                const TensorProduct<T>& t = tmesh.tensor_prods[k];

                // range of control points (same as TensorCtrlRange)
                bool valid = true;
                for (auto i = 0; i < dom_dim; i++)
                {
                    if (!b.rvalid[k * b.npsum + b.pofst[i] + param_ijk(i) - b.starts(i)])
                    {
                        valid = false;
                        break;
                    }
                }
                if (!valid)
                    continue;

                VectorXi& ijk = b.ijk;
                for (auto i = 0; i < dom_dim; i++)
                    ijk(i) = b.rstart[k * b.npsum + b.pofst[i] + param_ijk(i) - b.starts(i)];

                // iterate over the range, dim 0 fastest (same order as TmeshCtrlPts)
                while (true)
                {
                    size_t idx      = 0;
                    size_t stride   = 1;
                    size_t slot     = 0;
                    size_t sstride  = 1;
                    for (auto i = 0; i < dom_dim; i++)
                    {
                        idx     += ijk(i) * stride;
                        stride  *= t.nctrl_pts(i);
                        slot    += (ijk(i) - b.bmin[k](i)) * sstride;
                        sstride *= b.bsize[k](i);
                    }
                    slot += b.sofst[k];

                    // ownership and local knots, computed once per box (same values as TmeshCtrlPts)
                    if (b.sstate[slot] == 0)
                    {
                        T*                          knots   = &b.sknots[slot * b.kstride];
                        size_t                      j       = tc->t_ofst[k] + idx;
                        std::atomic<unsigned char>& state   = tc->state[j];
                        unsigned char               st      = state.load(std::memory_order_acquire);
                        bool                        owned;
                        if (st >= 2)                                                // cached
                        {
                            owned = (st == 2);
                            if (owned)
                                std::copy(&tc->knots[j * b.kstride], &tc->knots[(j + 1) * b.kstride], knots);
                        }
                        else
                        {
                            tmesh.ctrl_pt_anchor(t, ijk, b.anchor);
                            owned = OwnsAnchor(k, b.anchor);
                            if (owned)
                            {
                                tmesh.knot_intersections(b.anchor, b.local_knot_idxs);
                                for (auto i = 0, ofst = 0; i < dom_dim; ofst += p(i) + 2, i++)
                                    for (auto n = 0; n < p(i) + 2; n++)
                                        knots[ofst + n] = all_knots[i][b.local_knot_idxs[i][n]];
                            }
                            unsigned char expected = 0;                             // fill the shared cache entry too
                            if (st == 0 && state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel))
                            {
                                if (owned)
                                    std::copy(knots, knots + b.kstride, &tc->knots[j * b.kstride]);
                                state.store(owned ? 2 : 3, std::memory_order_release);
                            }
                        }
                        b.sstate[slot] = owned ? 1 : 2;
                    }

                    if (b.sstate[slot] == 1)
                    {
                        // product of basis functions in each dimension
                        T B = 1.0;
                        for (auto i = 0, ofst = 0; i < dom_dim; ofst += p(i) + 2, i++)
                        {
                            size_t e = slot * b.npsum + b.pofst[i] + param_ijk(i) - b.starts(i);
                            if (!b.tset[e])
                            {
                                b.tab[e]    = mfa_data.OneBasisFun(i, param(i), &b.sknots[slot * b.kstride + ofst], b.N.data());
                                b.tset[e]   = 1;
                            }
                            B *= b.tab[e];
                        }
                        out_pt += B * t.ctrl_pts.row(idx) * t.weights(idx);
                        B_sum  += B * t.weights(idx);
                    }

                    // next control point in the range
                    int i = 0;
                    for (; i < dom_dim; i++)
                    {
                        if (ijk(i) < b.rend[k * b.npsum + b.pofst[i] + param_ijk(i) - b.starts(i)])
                        {
                            ijk(i)++;
                            break;
                        }
                        ijk(i) = b.rstart[k * b.npsum + b.pofst[i] + param_ijk(i) - b.starts(i)];
                    }
                    if (i == dom_dim)
                        break;
                }       // control points in the tensor
            }       // tensors

            // divide by sum of weighted basis functions to make a partition of unity
            if (B_sum > 0.0)
                out_pt /= B_sum;
            else
                fmt::print(stderr, "WARNING: VolPt_tmesh(): B_sum = 0 when decoding param: [{}]\n", fmt::join(param, " "));
        }

        // decodes a structured grid of points with parameters param_grid, in tiles of points that are decoded with
        // VolPt_tmesh_box (same result as VolPt_tmesh at each point)
        // result row of point ijk is the linear index of ijk in the grid (dim 0 fastest); columns [min_dim, min_dim + dim)
        void DecodeGridBox(
                MatrixX<T>&                 result,                                 // (output) decoded points
                int                         min_dim,                                // first column to write
                const vector<vector<T>>&    param_grid,                             // parameters in each dim
                const VectorXi&             ndom_pts)                               // number of points in each dim
        {
            // tile size: about MFA_DECODE_BOX_TILE_PTS points per tile
            VectorXi tile_npts(dom_dim), ntiles(dom_dim);
            int ts = std::max(1, (int)std::lround(std::pow((double)MFA_DECODE_BOX_TILE_PTS, 1.0 / dom_dim)));
            for (auto i = 0; i < dom_dim; i++)
            {
                tile_npts(i)    = std::min(ts, (int)ndom_pts(i));
                ntiles(i)       = (ndom_pts(i) + tile_npts(i) - 1) / tile_npts(i);
            }
            VolIterator tile_iter(ntiles);
            VolIterator dom_iter(ndom_pts);
            int         ncols = mfa_data.dim();

            // decodes one tile
            auto decode_tile = [&](size_t tile_idx, TmeshBox& box, VectorXi& tile_ijk, VectorXi& starts,
                                   VectorXi& npts, VectorXi& param_ijk, VectorX<T>& param, VectorX<T>& cpt)
            {
                tile_iter.idx_ijk(tile_idx, tile_ijk);
                for (auto i = 0; i < dom_dim; i++)
                {
                    starts(i)   = tile_ijk(i) * tile_npts(i);
                    npts(i)     = std::min(tile_npts(i), (int)ndom_pts(i) - starts(i));
                }
                TmeshBoxSetup(box, param_grid, starts, npts);
                VolIterator pt_iter(npts, starts, ndom_pts);
                for (size_t n = 0; n < pt_iter.tot_iters(); n++)
                {
                    pt_iter.idx_ijk(n, param_ijk);
                    for (auto i = 0; i < dom_dim; i++)
                        param(i) = param_grid[i][param_ijk(i)];
                    VolPt_tmesh_box(box, param_ijk, param, cpt);
                    result.block(dom_iter.ijk_idx(param_ijk), min_dim, 1, ncols) = cpt.transpose();
                }
            };

#ifdef MFA_TBB
            enumerable_thread_specific<TmeshBox> thread_box;
            parallel_for(blocked_range<size_t>(0, tile_iter.tot_iters()), [&](blocked_range<size_t>& r)
            {
                VectorXi    tile_ijk(dom_dim), starts(dom_dim), npts(dom_dim), param_ijk(dom_dim);
                VectorX<T>  param(dom_dim), cpt(ncols);
                TmeshBox&   box = thread_box.local();
                for (size_t tile_idx = r.begin(); tile_idx < r.end(); tile_idx++)
                    decode_tile(tile_idx, box, tile_ijk, starts, npts, param_ijk, param, cpt);
            });
#else
            TmeshBox    box;
            VectorXi    tile_ijk(dom_dim), starts(dom_dim), npts(dom_dim), param_ijk(dom_dim);
            VectorX<T>  param(dom_dim), cpt(ncols);
            for (size_t tile_idx = 0; tile_idx < tile_iter.tot_iters(); tile_idx++)
                decode_tile(tile_idx, box, tile_ijk, starts, npts, param_ijk, param, cpt);
#endif
        }

#endif  // MFA_DECODE_BOX

#if defined(MFA_RESOLVE_PARENT_BAND) || defined(MFA_DEBUG_STAGES)

        // one control point contribution to a decoded point
        struct CtrlPtContrib
        {
            TensorIdx   t_idx;                                                      // tensor containing the control point
            size_t      row;                                                        // row of the control point in t.ctrl_pts
            T           B;                                                          // (unnormalized) weighted basis function product
        };

        // same logic as VolPt_tmesh (overlays version) but instead of summing, returns the list of control point
        // contributions and the sum of the weighted basis functions
        // decoded point = sum(contribs[i].B * ctrl_pts(contribs[i].row)) / B_sum
        // must be kept consistent with VolPt_tmesh
        void VolPt_tmesh_contribs(
                const VectorX<T>&       param,                                      // parameters of point to decode
                vector<CtrlPtContrib>&  contribs,                                   // (output) control point contributions
                T&                      B_sum) const                                // (output) sum of weighted basis functions
        {
            auto& dom_dim   = mfa_data.dom_dim;
            auto& tmesh     = mfa_data.tmesh;
            auto& all_knots = tmesh.all_knots;
            auto& p         = mfa_data.p;

            contribs.clear();
            B_sum = 0.0;

            TmeshCtrlPts(param, [&](TensorIdx k, size_t idx, T B)                   // same control points as VolPt_tmesh
            {
                B *= tmesh.tensor_prods[k].weights(idx);
                if (B != 0.0)
                    contribs.push_back({ k, idx, B });
                B_sum += B;
            });
        }

#endif  // MFA_RESOLVE_PARENT_BAND || MFA_DEBUG_STAGES

#endif      // overlays version

        // compute a point from a NURBS n-d volume at a given parameter value
        // slower version for single points
        void VolPt(
                const VectorX<T>&       param,      // parameter value in each dim. of desired point
                VectorX<T>&             out_pt,     // (output) point, allocated by caller
                const TensorProduct<T>& tensor)     // tensor product to use for decoding
        {
            VectorXi no_ders;                   // size 0 vector means no derivatives
            VolPt(param, out_pt, tensor, no_ders);
        }

        // compute a point from a NURBS n-d volume at a given parameter value
        // faster version for multiple points, reuses decode info
        void VolPt(
                const VectorX<T>&       param,      // parameter value in each dim. of desired point
                VectorX<T>&             out_pt,     // (output) point, allocated by caller
                DecodeInfo<T>&          di,         // reusable decode info allocated by caller (more efficient when calling VolPt multiple times)
                const TensorProduct<T>& tensor)     // tensor product to use for decoding
        {
            VectorXi no_ders;                   // size 0 vector means no derivatives
            VolPt(param, out_pt, di, tensor, no_ders);
        }

        // compute a point from a NURBS n-d volume at a given parameter value
        // slower version for single points
        // algorithm 4.3, Piegl & Tiller (P&T) p.134
        void VolPt(
                const VectorX<T>&       param,      // parameter value in each dim. of desired point
                VectorX<T>&             out_pt,     // (output) point, allocated by caller
                const TensorProduct<T>& tensor,     // tensor product to use for decoding
                const VectorXi&         derivs)     // derivative to take in each domain dim. (0 = value, 1 = 1st deriv, 2 = 2nd deriv, ...)
                                                    // pass size-0 vector if unused
        {
            int last = mfa_data.tmesh.tensor_prods[0].ctrl_pts.cols() - 1;      // last coordinate of control point
            if (derivs.size())                                                  // extra check for derivatives, won't slow down normal point evaluation
            {
                if (derivs.size() != mfa_data.p.size())
                {
                    throw MFAError(fmt::format("VolPt: size of derivatives vector ({}) is not the same as the number of domain dimensions ({})",
                                            derivs.size(), mfa_data.p.size()));
                }
                for (auto i = 0; i < mfa_data.p.size(); i++)
                {
                    if (derivs(i) > mfa_data.p(i))
                    {
                        fmt::print(stderr, "WARNING: In dimension {}, trying to take derivative {} of an MFA with degree {} will result in 0. This may not be what you want\n",
                                i, derivs(i), mfa_data.p(i));
                        }
                }
            }

            // init
            vector <MatrixX<T>> N(mfa_data.p.size());                           // basis functions in each dim.
            vector<VectorX<T>>  temp(mfa_data.p.size());                        // temporary point in each dim.
            vector<int>         span(mfa_data.p.size());                        // span in each dim.
            VectorX<T>          ctrl_pt(last + 1);                              // one control point
            int                 ctrl_idx;                                       // control point linear ordering index
            VectorX<T>          temp_denom = VectorX<T>::Zero(mfa_data.p.size());// temporary rational NURBS denominator in each dim

            // set up the volume iterator
            VectorXi npts = mfa_data.p + VectorXi::Ones(mfa_data.dom_dim);      // local support is p + 1 in each dim.
            VolIterator vol_iter(npts);                                         // for iterating in a flat loop over n dimensions

            // basis funs
            for (size_t i = 0; i < mfa_data.dom_dim; i++)                       // for all dims
            {
                temp[i]    = VectorX<T>::Zero(last + 1);
                span[i]    = mfa_data.tmesh.FindSpan(i, param(i), tensor);
                N[i]       = MatrixX<T>::Zero(1, tensor.nctrl_pts(i));
                if (derivs.size() && derivs(i))
                {
#if !defined(MFA_TMESH) && !defined(MFA_OVERLAYS)   // original version for one tensor product
                    MatrixX<T> Ders = MatrixX<T>::Zero(derivs(i) + 1, tensor.nctrl_pts(i));
                    mfa_data.DerBasisFuns(i, param(i), span[i], derivs(i), Ders);
                    N[i].row(0) = Ders.row(derivs(i));
#endif
                }
                else
                {
#if defined(MFA_TMESH) || defined(MFA_OVERLAYS)    // tmesh or overlays version
                    mfa_data.BasisFuns(i, param(i), span[i], N[i], 0);
#else               // original version for one tensor product
                    mfa_data.OrigBasisFuns(i, param(i), span[i], N[i], 0);
#endif
                }
            }

            // linear index of first control point
            ctrl_idx = 0;
            for (int j = 0; j < mfa_data.p.size(); j++)
                ctrl_idx += (span[j] - mfa_data.p(j) + ct(0, j)) * cs[j];
            size_t start_ctrl_idx = ctrl_idx;

            while (!vol_iter.done())
            {
                // always compute the point in the first dimension
                ctrl_pt = tensor.ctrl_pts.row(ctrl_idx);
                T w     = tensor.weights(ctrl_idx);

#ifdef WEIGH_ALL_DIMS                                                           // weigh all dimensions
                temp[0] += (N[0])(0, vol_iter.idx_dim(0) + span[0] - mfa_data.p(0)) * ctrl_pt * w;
#else                                                                           // weigh only range dimension
                for (auto j = 0; j < last; j++)
                    (temp[0])(j) += (N[0])(0, vol_iter.idx_dim(0) + span[0] - mfa_data.p(0)) * ctrl_pt(j);
                (temp[0])(last) += (N[0])(0, vol_iter.idx_dim(0) + span[0] - mfa_data.p(0)) * ctrl_pt(last) * w;
#endif

                temp_denom(0) += w * N[0](0, vol_iter.idx_dim(0) + span[0] - mfa_data.p(0));

                vol_iter.incr_iter();                                           // must call near bottom of loop, but before checking for done span below

                // for all dimensions except last, check if span is finished
                ctrl_idx = start_ctrl_idx;
                for (size_t k = 0; k < mfa_data.p.size(); k++)
                {
                    if (vol_iter.cur_iter() < vol_iter.tot_iters())
                        ctrl_idx += ct(vol_iter.cur_iter(), k) * cs[k];         // ctrl_idx for the next iteration
                    if (k < mfa_data.dom_dim - 1 && vol_iter.done(k))
                    {
                        // compute point in next higher dimension and reset computation for current dim
                        // use prev_idx_dim because iterator was already incremented above
                        temp[k + 1]        += (N[k + 1])(0, vol_iter.prev_idx_dim(k + 1) + span[k + 1] - mfa_data.p(k + 1)) * temp[k];
                        temp_denom(k + 1)  += temp_denom(k) * N[k + 1](0, vol_iter.prev_idx_dim(k + 1) + span[k + 1] - mfa_data.p(k + 1));
                        temp_denom(k)       = 0.0;
                        temp[k]             = VectorX<T>::Zero(last + 1);
                    }
                }
            }

            T denom;                                                            // rational denominator
            if (derivs.size() && derivs.sum())
                denom = 1.0;                                                    // TODO: weights for derivatives not implemented yet
            else
                denom = temp_denom(mfa_data.p.size() - 1);

#ifdef WEIGH_ALL_DIMS                                                           // weigh all dimensions
            out_pt = temp[mfa_data.p.size() - 1] / denom;
#else                                                                           // weigh only range dimension
            out_pt   = temp[mfa_data.p.size() - 1];
            out_pt(last) /= denom;
#endif

        }

        // compute a point from a NURBS n-d volume at a given parameter value
        // slower version for single points
        // explicit full set of control points and weights
        // used only for testing tmesh during development (deprecate/remove eventually)
        // algorithm 4.3, Piegl & Tiller (P&T) p.134
        void VolPt(
                const VectorX<T>&       param,              // parameter value in each dim. of desired point
                VectorX<T>&             out_pt,             // (output) point, allocated by caller
                const VectorXi&         nctrl_pts,          // number of control points
                const MatrixX<T>&       ctrl_pts,           // p+1 control points per dimension, linearized
                const VectorX<T>&       weights)            // p+1 weights per dimension, linearized
        {
            int last = ctrl_pts.cols() - 1;                 // last coordinate of control point

            // init
            vector <MatrixX<T>> N(mfa_data.p.size());       // basis functions in each dim.
            vector<VectorX<T>>  temp(mfa_data.p.size());    // temporary point in each dim.
            vector<int>         span(mfa_data.p.size());    // span in each dim.
            VectorX<T>          ctrl_pt(last + 1);          // one control point
            int                 ctrl_idx;                   // control point linear ordering index
            VectorX<T>          temp_denom = VectorX<T>::Zero(mfa_data.p.size());     // temporary rational NURBS denominator in each dim

            // set up the volume iterator
            VectorXi npts = mfa_data.p + VectorXi::Ones(mfa_data.dom_dim);      // local support is p + 1 in each dim.
            VolIterator vol_iter(npts);                                         // for iterating in a flat loop over n dimensions

            // basis funs
            for (size_t i = 0; i < mfa_data.dom_dim; i++)   // for all dims
            {
                temp[i]    = VectorX<T>::Zero(last + 1);
                span[i]    = mfa_data.tmesh.FindSpan(i, param(i), nctrl_pts(i));
                N[i]       = MatrixX<T>::Zero(1, nctrl_pts(i));

                mfa_data.OrigBasisFuns(i, param(i), span[i], N[i], 0);
            }

            // linear index of first control point
            ctrl_idx = 0;
            for (int j = 0; j < mfa_data.p.size(); j++)
                ctrl_idx += (span[j] - mfa_data.p(j) + ct(0, j)) * cs[j];
            size_t start_ctrl_idx = ctrl_idx;

            while (!vol_iter.done())
            {
                // always compute the point in the first dimension
                ctrl_pt = ctrl_pts.row(ctrl_idx);
                T w     = weights(ctrl_idx);

#ifdef WEIGH_ALL_DIMS                                       // weigh all dimensions
                temp[0] += (N[0])(0, vol_iter.idx_dim(0) + span[0] - mfa_data.p(0)) * ctrl_pt * w;
#else                                                       // weigh only range dimension
                for (auto j = 0; j < last; j++)
                    (temp[0])(j) += (N[0])(0, vol_iter.idx_dim(0) + span[0] - mfa_data.p(0)) * ctrl_pt(j);
                (temp[0])(last) += (N[0])(0, vol_iter.idx_dim(0) + span[0] - mfa_data.p(0)) * ctrl_pt(last) * w;
#endif

                temp_denom(0) += w * N[0](0, vol_iter.idx_dim(0) + span[0] - mfa_data.p(0));

                vol_iter.incr_iter();                                           // must call near bottom of loop, but before checking for done span below

                // for all dimensions except last, check if span is finished
                ctrl_idx = start_ctrl_idx;
                for (size_t k = 0; k < mfa_data.p.size(); k++)
                {
                    if (vol_iter.cur_iter() < vol_iter.tot_iters())
                        ctrl_idx += ct(vol_iter.cur_iter(), k) * cs[k];         // ctrl_idx for the next iteration
                    if (k < mfa_data.dom_dim - 1 && vol_iter.done(k))
                    {
                        // compute point in next higher dimension and reset computation for current dim
                        temp[k + 1]        += (N[k + 1])(0, vol_iter.prev_idx_dim(k + 1) + span[k + 1] - mfa_data.p(k + 1)) * temp[k];
                        temp_denom(k + 1)  += temp_denom(k) * N[k + 1](0, vol_iter.prev_idx_dim(k + 1) + span[k + 1] - mfa_data.p(k + 1));
                        temp_denom(k)       = 0.0;
                        temp[k]             = VectorX<T>::Zero(last + 1);
                    }
                }
            }

            T denom;                                        // rational denominator
            denom = temp_denom(mfa_data.p.size() - 1);

#ifdef WEIGH_ALL_DIMS                                       // weigh all dimensions
            out_pt = temp[mfa_data.p.size() - 1] / denom;
#else                                                       // weigh only range dimension
            out_pt   = temp[mfa_data.p.size() - 1];
            out_pt(last) /= denom;
#endif

        }


        //    TODO: This function has a bug somewhere, perhaps an indexing error. It saves at least 10%
        //          time over FastVolPt when the data is on a grid, maybe more. Still is a good idea of
        //          a function, but don't have time to debug it now --DL
        //
        // // Fast implementation of VolPt for simple MFA models with precomputed basis functions
        // // Requirements:
        // //   * Model does not use weights (must define MFA_NO_WEIGHTS)
        // //   * Science variable must be one-dimensional
        // //   * Cannot compute derivatives
        // //   * Does not support TMesh
        // void FastVolPtGrid
        // (
        //     const VectorXi&             ijk,        // ijk index of grid domain point being decoded
        //     const VectorX<T>&           param,      // parameter value in each dim. of desired point
        //     VectorX<T>&             out_pt,     // (output) point, allocated by caller
        //     FastDecodeInfo<T>&      di,         // reusable decode info allocated by caller (more efficient when calling VolPt multiple times)
        //     const TensorProduct<T>& tensor,    // tensor product to use for decoding
        //     vector<MatrixX<T>>&         NN ) const       // precomputed basis functions at grid
        // {

        //     throw MFAError("FastVolPtGrid has a bug, fix it!");
        //     // compute spans and basis functions for the given parameters
        //     for (int i = 0; i < dom_dim; i++)
        //     {
        //         di.span[i] = mfa_data.tmesh.FindSpan(i, param(i));

        //         for (int l = 0; l < di.N[i].size(); l++)
        //         {
        //             di.N[i][l] = NN[i](ijk(i), di.span[i] - mfa_data.p(i));
        //         }
        //     }

        //     // ** The rest of this function is identical to FastVolPt

        //     // compute linear index of first control point
        //     int start_ctrl_idx = 0;
        //     for (int j = 0; j < mfa_data.dom_dim; j++)
        //         start_ctrl_idx += (di.span[j] - mfa_data.p(j)) * cs[j];

        //     // * The remaining loops perform the sums and products of basis functions across different
        //     //   dimensions. This loop looks different from the old VolPt loop in order to remove the
        //     //   step to check if a control point is at the "end" of some dimension. Instead, we compute
        //     //   a series of temporary sums, which are stored in di.t[i] (i = current dimension).
        //     // * We separate out the first dimension because this is the only place where
        //     //   control points are accessed. 
        //     // * This setup requires more temporary vectors (the largest of which is of size q^{d-1}), but
        //     //   the time spent accumulating basis functions is reduced by about 10-20%

        //     // First domain dimension, we multiply basis functions with control points
        //     for (int m = 0, id = 0; m < tot_iters; m += q0, id++)
        //     {
        //         di.ctrl_idx = start_ctrl_idx + jumps(m);

        //         di.t[0][id] = di.N[0][0] * tensor.ctrl_pts(di.ctrl_idx);
        //         for (int a = 1; a < q0; a++)
        //         {
        //             di.t[0][id] += di.N[0][a] * tensor.ctrl_pts(di.ctrl_idx + a);
        //         }
        //     }

        //     // For all subsequent dimensions, we multiply basis functions with temporary sums
        //     int qcur = 0, tsz = 0;
        //     for (int k = 1; k < mfa_data.dom_dim; k++)
        //     {
        //         qcur = q[k];
        //         tsz = di.t[k-1].size();
        //         for (int m = 0, id = 0; m < tsz; m += qcur, id++)
        //         {
        //             di.t[k][id] = di.N[k][0] * di.t[k-1][m];
        //             for (int l = 1; l < qcur; l++)
        //             {
        //                 di.t[k][id] += di.N[k][l] * di.t[k-1][m + l];
        //             }
        //         }
        //     }

        //     out_pt(0) = di.t[mfa_data.dom_dim - 1][0];
        // }

        // compute a point from a NURBS n-d volume at a given parameter value
        // fastest version for multiple points, reuses computed basis functions
        // only values, no derivatives, because basis functions were not saved for derivatives
        // algorithm 4.3, Piegl & Tiller (P&T) p.134
        void VolPt_saved_basis_grid(
                const VectorXi&             ijk,        // ijk index of grid domain point being decoded
                const VectorX<T>&           param,      // parameter value in each dim. of desired point
                VectorX<T>&                 out_pt,     // (output) point, allocated by caller
                DecodeInfo<T>&              di,         // reusable decode info allocated by caller (more efficient when calling VolPt multiple times)
                const TensorProduct<T>&     tensor,     // tensor product to use for decoding
                vector<MatrixX<T>>&         NN )        // precomputed basis functions at grid
        {
            int last = tensor.ctrl_pts.cols() - 1;

            di.Reset_saved_basis(mfa_data);

            // set up the volume iterator
            VectorXi npts = mfa_data.p + VectorXi::Ones(mfa_data.dom_dim);      // local support is p + 1 in each dim.
            VolIterator vol_iter(npts);                                         // for iterating in a flat loop over n dimensions

            // linear index of first control point
            di.ctrl_idx = 0;
            for (int j = 0; j < mfa_data.dom_dim; j++)
            {
                di.span[j]    = mfa_data.tmesh.FindSpan(j, param(j), tensor);
                di.ctrl_idx += (di.span[j] - mfa_data.p(j) + ct(0, j)) * cs[j];
            }
            size_t start_ctrl_idx = di.ctrl_idx;
#ifdef PRINT_DEBUG
                // TODO: This should probably be a TRACE (verbose>=3) instead of PRINT_DEBUG
                {
                    if (mfa_data.dom_dim > 1)
                        fmt::print(stderr, "        span_0->{}  span_1->{} di.ctrl_idx start: {} \n", di.span[0], di.span[1], start_ctrl_idx );
                    else
                        fmt::print(stderr, "        span_0->{}  di.ctrl_idx start: {} \n", di.span[0], start_ctrl_idx );
                }
#endif
            //int counter_patch = 0; // these to understand how we advance in serial
            while (!vol_iter.done())
            {
                // always compute the point in the first dimension
                di.ctrl_pt  = tensor.ctrl_pts.row(di.ctrl_idx);
                T w         = tensor.weights(di.ctrl_idx);
#ifdef PRINT_DEBUG
                //if ( ijk[0] < 5 && ijk[1] < 5 )
                {
                    if (mfa_data.dom_dim > 1)
                        fmt::print(stderr, "          di.ctrl_index={}  vol_it:{} i0->{}  i1->{} ctrl_pt: {} \n",  di.ctrl_idx,
                            vol_iter.cur_iter(), vol_iter.idx_dim(0), vol_iter.idx_dim(1) ,di.ctrl_pt(last));
                    else
                        fmt::print(stderr, "          di.ctrl_index={}  vol_it:{} i0->{}  ctrl_pt: {} NN={}\n",  di.ctrl_idx,
                                                    vol_iter.cur_iter(), vol_iter.idx_dim(0) ,di.ctrl_pt(last),
                                                    NN[0]( ijk(0) , vol_iter.idx_dim(0) + di.span[0] - mfa_data.p(0) )  );
                }
#endif
#ifdef WEIGH_ALL_DIMS                                                           // weigh all dimensions
                di.temp[0] += (NN[0])(ijk(0), vol_iter.idx_dim(0) + di.span[0] - mfa_data.p(0)) * di.ctrl_pt * w;
#else                                                                           // weigh only range dimension
                for (auto j = 0; j < last; j++)
                    (di.temp[0])(j) += (NN[0])(ijk(0), vol_iter.idx_dim(0) + di.span[0] - mfa_data.p(0)) * di.ctrl_pt(j);
                (di.temp[0])(last) += (NN[0])(ijk(0), vol_iter.idx_dim(0) + di.span[0] - mfa_data.p(0)) * di.ctrl_pt(last) * w;
#endif

                di.temp_denom(0) += w * NN[0](ijk(0), vol_iter.idx_dim(0) + di.span[0] - mfa_data.p(0));

                vol_iter.incr_iter();                                           // must call near bottom of loop, but before checking for done span below

                // for all dimensions except last, check if span is finished
                di.ctrl_idx = start_ctrl_idx;

                for (size_t k = 0; k < mfa_data.dom_dim; k++)
                {
                    if (vol_iter.cur_iter() < vol_iter.tot_iters())
                    {
                        di.ctrl_idx += ct(vol_iter.cur_iter(), k) * cs[k];      // ctrl_idx for the next iteration
                    }
                    if (k < mfa_data.dom_dim - 1 && vol_iter.done(k))
                    {
                        // compute point in next higher dimension and reset computation for current dim
                        // use prev_idx_dim because iterator was already incremented above
                        di.temp[k + 1]        += (NN[k + 1])(ijk(k + 1), vol_iter.prev_idx_dim(k + 1) + di.span[k + 1] - mfa_data.p(k + 1)) * di.temp[k];

                        di.temp_denom(k + 1)  += di.temp_denom(k) * NN[k + 1](ijk(k + 1), vol_iter.prev_idx_dim(k + 1) + di.span[k + 1] - mfa_data.p(k + 1));
                        di.temp_denom(k)       = 0.0;
                        di.temp[k].setZero();
                    }
                }
                //counter_patch++;
            }

            T denom = di.temp_denom(mfa_data.dom_dim - 1);                      // rational denominator

#ifdef WEIGH_ALL_DIMS                                                           // weigh all dimensions
            out_pt = di.temp[mfa_data.dom_dim - 1] / denom;
#else                                                                           // weigh only range dimension
            out_pt   = di.temp[mfa_data.dom_dim - 1];
            out_pt(last) /= denom;
#endif
        }
#undef PRINT_DEBUG
        // compute a point from a NURBS n-d volume at a given parameter value
        // faster version for multiple points, reuses decode info, but recomputes basis functions
        // algorithm 4.3, Piegl & Tiller (P&T) p.134
        void VolPt(
                const VectorX<T>&       param,      // parameter value in each dim. of desired point
                VectorX<T>&             out_pt,     // (output) point, allocated by caller
                DecodeInfo<T>&          di,         // reusable decode info allocated by caller (more efficient when calling VolPt multiple times)
                const TensorProduct<T>& tensor,     // tensor product to use for decoding
                const VectorXi&         derivs)     // derivative to take in each domain dim. (0 = value, 1 = 1st deriv, 2 = 2nd deriv, ...)
                                                    // pass size-0 vector if unused
        {
            int last = tensor.ctrl_pts.cols() - 1;
            if (derivs.size())                                                  // extra check for derivatives, won't slow down normal point evaluation
            {
                if (derivs.size() != mfa_data.dom_dim)
                {
                    throw MFAError(fmt::format("VolPt: size of derivatives vector ({}) is not the same as the number of domain dimensions ({})",
                                            derivs.size(), mfa_data.dom_dim));
                }
                for (auto i = 0; i < mfa_data.dom_dim; i++)
                {
                    if (derivs(i) > mfa_data.p(i))
                    {
                        fmt::print(stderr, "WARNING: In dimension {}, trying to take derivative {} of an MFA with degree {} will result in 0. This may not be what you want\n",
                                i, derivs(i), mfa_data.p(i));
                    }
                }
            }

            di.Reset(mfa_data, derivs);

            // set up the volume iterator
            VectorXi npts = mfa_data.p + VectorXi::Ones(mfa_data.dom_dim);      // local support is p + 1 in each dim.
            VolIterator vol_iter(npts);                                         // for iterating in a flat loop over n dimensions

            // basis funs
            for (size_t i = 0; i < mfa_data.dom_dim; i++)                       // for all dims
            {
                di.span[i]    = mfa_data.tmesh.FindSpan(i, param(i), tensor);

                if (derivs.size() && derivs(i))
                {
#if !defined(MFA_TMESH) && !defined(MFA_OVERLAYS)   // original version for one tensor product
                    mfa_data.DerBasisFuns(i, param(i), di.span[i], derivs(i), di.ders[i]);
                    di.N[i].row(0) = di.ders[i].row(derivs(i));
#endif
                }
                else
                {
#if defined(MFA_TMESH) || defined(MFA_OVERLAYS)    // tmesh or overlays version
                    mfa_data.BasisFuns(i, param(i), di.span[i], di.N[i], 0);
#else               // original version for one tensor product
                    mfa_data.OrigBasisFuns(i, param(i), di.span[i], di.N[i], 0);
#endif
                }
            }

            // linear index of first control point
            di.ctrl_idx = 0;
            for (int j = 0; j < mfa_data.dom_dim; j++)
                di.ctrl_idx += (di.span[j] - mfa_data.p(j) + ct(0, j)) * cs[j];
            size_t start_ctrl_idx = di.ctrl_idx;

            while (!vol_iter.done())
            {
                // always compute the point in the first dimension
                di.ctrl_pt  = tensor.ctrl_pts.row(di.ctrl_idx);
                T w         = tensor.weights(di.ctrl_idx);

#ifdef WEIGH_ALL_DIMS                                                           // weigh all dimensions
                di.temp[0] += (di.N[0])(0, vol_iter.idx_dim(0) + di.span[0] - mfa_data.p(0)) * di.ctrl_pt * w;
#else                                                                           // weigh only range dimension
                for (auto j = 0; j < last; j++)
                    (di.temp[0])(j) += (di.N[0])(0, vol_iter.idx_dim(0) + di.span[0] - mfa_data.p(0)) * di.ctrl_pt(j);
                (di.temp[0])(last) += (di.N[0])(0, vol_iter.idx_dim(0) + di.span[0] - mfa_data.p(0)) * di.ctrl_pt(last) * w;
#endif

                di.temp_denom(0) += w * di.N[0](0, vol_iter.idx_dim(0) + di.span[0] - mfa_data.p(0));

                vol_iter.incr_iter();                                           // must call near bottom of loop, but before checking for done span below

                // for all dimensions except last, check if span is finished
                di.ctrl_idx = start_ctrl_idx;
                for (size_t k = 0; k < mfa_data.dom_dim; k++)
                {
                    if (vol_iter.cur_iter() < vol_iter.tot_iters())
                        di.ctrl_idx += ct(vol_iter.cur_iter(), k) * cs[k];      // ctrl_idx for the next iteration
                    if (k < mfa_data.dom_dim - 1 && vol_iter.done(k))
                    {
                        // compute point in next higher dimension and reset computation for current dim
                        // use prev_idx_dim because iterator was already incremented above
                        di.temp[k + 1]        += (di.N[k + 1])(0, vol_iter.prev_idx_dim(k + 1) + di.span[k + 1] - mfa_data.p(k + 1)) * di.temp[k];
                        di.temp_denom(k + 1)  += di.temp_denom(k) * di.N[k + 1](0, vol_iter.prev_idx_dim(k + 1) + di.span[k + 1] - mfa_data.p(k + 1));
                        di.temp_denom(k)       = 0.0;
                        di.temp[k].setZero();
                    }
                }
            }

            T denom;                                                            // rational denominator
            if (derivs.size() && derivs.sum())
                denom = 1.0;                                                    // TODO: weights for derivatives not implemented yet
            else
                denom = di.temp_denom(mfa_data.dom_dim - 1);

#ifdef WEIGH_ALL_DIMS                                                           // weigh all dimensions
            out_pt = di.temp[mfa_data.dom_dim - 1] / denom;
#else                                                                           // weigh only range dimension
            out_pt   = di.temp[mfa_data.dom_dim - 1];
            out_pt(last) /= denom;
#endif
        }


        void FastGrad(
            const VectorX<T>&           param,
            FastDecodeInfo<T>&          di,
            const TensorProduct<T>&     tensor,
            VectorX<T>&                 out_grad,
            T*                          out_val = nullptr)
        {
#if !defined(MFA_TMESH) && !defined(MFA_OVERLAYS)
fmt::print(stderr, "ERROR: Cannot use FastGrad with TMesh or Overlays\n");
exit(1);
#endif
#ifndef MFA_NO_WEIGHTS
fmt::print(stderr, "ERROR: Must define MFA_NO_WEIGHTS to use FastGrad\n");
exit(1);
#endif

            assert(di.D[0].size() == 2);   // ensures D has been resized to hold 1st derivs
            assert(di.M != nullptr);

            // Compute the point value of the B-spline if out_val is not NULL
            int end_d = -1;
            if (out_val == nullptr)
                end_d = dom_dim;
            else
                end_d = dom_dim + 1;

            // Compute spans, basis functions, and derivatives of basis functions for the given parameters
            // This small loop accounts for ~40% of the total time for this method (measured 11/16/21 for 3d, p=4, ctrlpts=30)
            for (int i = 0; i < dom_dim; i++)
            {
                di.span[i] = mfa_data.tmesh.FindSpan(i, param(i));
                mfa_data.FastBasisFunsDers(i, param(i), di.span[i], 1, di.D[i], di.bfi);
            }

            // The remainder of this method computes the usual sum for decoding points:
            //
            // sum_i sum_j ... sum_l N_i()*N_j()*...*N_l() * P_ij...l 
            //
            // except, for each directional derivative we multiply by the derivative of 
            // the corresponding basis function instead.
            //
            // This is best computed as a series of "n-mode tensor-vector products":
            // sum_i N_i * (sum_j N_j * (.... * (sum_l N_l*P_ij...l)))
            // (see "Tensor Decompositions and Applications", Kolda and Bader, chap 2.5)
            // 
            // that is, we compute the inner sum (with the control points) first, 
            // and then multiply that with the next most-inner sum, working our way out.
            // This requires less computational complexity than a VolIterator-style sum.

            // Description of the M[][][] notation:
            //     As we loop through the different domain dimensions, sometimes we need 
            //     to multiply by basis functions and sometimes we need to multiply by 
            //     products of basis functions. In particular, if we are computing the 
            //     deriv in the i^th directions, then we must replace basis functions
            //     in the i^th direction with derivs in the i^th direction.
            //
            //     We don't want any if-else logic buried deep in a nested loop, so we 
            //     create a structure, M,which aliases the vectors of basis functions 
            //     and derivatives of basis functions.
            // 
            //     In particular, M[d][k] points to the vector of basis functions in the
            //     k^th direction, EXCEPT when d=k. When d=k, M[d][k] points to the 
            //     vector of derivatives of basis functions in the k^th direction. This 
            //     allows us to write a loop over all derivative directions that doesn't
            //     need to switch  based on the special case when d=k.
            //     
            //     M is initialized by a call to FastDecodeInfo::ResizeDers(), which MUST
            //     be called ahead of time. This method allocates/frees memory and 
            //     should not be called repeatedly. In practice, it should  only be 
            //     necessary to call ResizeDers() once, probably right after construction
            //     of the FastDecodeInfo object.
            //
            //     The pointers in M alias the matrices di.D[0], di.D[1], .... Therefore,
            //     it is only necessary to fill these D matrices and the data can then 
            //     be accessed via M.

            // compute linear index of first control point
            int start_ctrl_idx = 0;
            for (int j = 0; j < dom_dim; j++)
                start_ctrl_idx += (di.span[j] - mfa_data.p(j)) * cs[j];

            // Compute the 0-mode vector product
            // This is the only time we need to access the control points
            for (int m = 0, id = 0; m < tot_iters; m += q0, id++)
            {
                di.ctrl_idx = start_ctrl_idx + jumps(m);

                // Separate 1st iteration to avoid zero-initialization
                di.td[0][0][id] = di.M[0][0][0] * tensor.ctrl_pts(di.ctrl_idx);
                di.t[0][id] = di.M[1][0][0] * tensor.ctrl_pts(di.ctrl_idx);
                for (int a = 1; a < q0; a++)
                {
                    // For this first loop, there are only two cases: multiply control 
                    // points by the basis functions, or multiply control points by 
                    // derivative of basis functions. We save time by only computing 
                    // each case once, and then copying the result as needed, below.
                    di.td[0][0][id] += di.M[0][0][a] * tensor.ctrl_pts(di.ctrl_idx + a);    // der basis fun * ctl pts
                    di.t[0][id] += di.M[1][0][a] * tensor.ctrl_pts(di.ctrl_idx + a);        // basis fun * ctl pts
                }
            }
            for (int d = 1; d < end_d; d++) // In this special case, the values for d >= 1 are the same 
            {
                for (int id = 0; id < di.td[d][0].size(); id++)
                {
                    di.td[d][0][id] = di.t[0][id];
                }
            }

            // For each derivative, d, compute the remaining k-mode vector products.
            int qcur = 0, tsz = 0;
            for (int d = 0; d < end_d; d++) // for each derivative
            {
                for (int k = 1; k < dom_dim; k++)   // for each direction to perform a k-mode tensor-vector product
                {
                    qcur = q[k];
                    tsz = di.td[d][k-1].size();

                    // Perform the k-mode vector product
                    for (int m = 0, id = 0; m < tsz; m += qcur, id++)
                    {
                        di.td[d][k][id] = di.M[d][k][0] * di.td[d][k-1][m];
                        for (int l = 1; l < qcur; l++)
                        {
                            di.td[d][k][id] += di.M[d][k][l] * di.td[d][k-1][m + l];
                        }
                    }
                }
            } 

            for (int d = 0; d < dom_dim; d++)
                out_grad(d) = di.td[d][dom_dim - 1][0];

            if (out_val != nullptr)
                *out_val = di.td[dom_dim][dom_dim - 1][0];
        }

        // Fast implementation of VolPt for simple MFA models
        // Requirements:
        //   * Model does not use weights (must define MFA_NO_WEIGHTS)
        //   * Science variable must be one-dimensional
        //   * Cannot compute derivatives
        //   * Does not support TMesh
        void FastVolPt(
            const VectorX<T>&           param,      // parameter value in each dim. of desired point
                VectorX<T>&             out_pt,     // (output) point, allocated by caller
                FastDecodeInfo<T>&      di,         // reusable decode info allocated by caller (more efficient when calling VolPt multiple times)
                const TensorProduct<T>& tensor) const    // tensor product to use for decoding
        {
#if !defined(MFA_TMESH) && !defined(MFA_OVERLAYS)
fmt::print(stderr, "ERROR: Cannot use FastVolPt with TMesh or Overlays\n");
exit(1);
#endif
#ifndef MFA_NO_WEIGHTS
fmt::print(stderr, "ERROR: Must define MFA_NO_WEIGHTS to use FastVolPt\n");
exit(1);
#endif
            // compute spans and basis functions for the given parameters
            for (int i = 0; i < dom_dim; i++)
            {
                di.span[i] = mfa_data.tmesh.FindSpan(i, param(i));

                mfa_data.FastBasisFuns(i, param(i), di.span[i], di.N[i], di.bfi);
            }

            // compute linear index of first control point
            int start_ctrl_idx = 0;
            for (int j = 0; j < mfa_data.dom_dim; j++)
                start_ctrl_idx += (di.span[j] - mfa_data.p(j)) * cs[j];


            // * The remaining loops perform the sums and products of basis functions across different
            //   dimensions. This loop looks different from the old VolPt loop in order to remove the
            //   step to check if a control point is at the "end" of some dimension. Instead, we compute
            //   a series of temporary sums, which are stored in di.t[i] (i = current dimension).
            // * We separate out the first dimension because this is the only place where
            //   control points are accessed. 
            // * This setup requires more temporary vectors (the largest of which is of size q^{d-1}), but
            //   the time spent accumulating basis functions is reduced by about 10-20%

            // First domain dimension, we multiply basis functions with control points
            for (int m = 0, id = 0; m < tot_iters; m += q0, id++)
            {
                di.ctrl_idx = start_ctrl_idx + jumps(m);

                di.t[0][id] = di.N[0][0] * tensor.ctrl_pts(di.ctrl_idx);
                for (int a = 1; a < q0; a++)
                {
                    di.t[0][id] += di.N[0][a] * tensor.ctrl_pts(di.ctrl_idx + a);
                }
            }

            // For all subsequent dimensions, we multiply basis functions with temporary sums
            int qcur = 0, tsz = 0;
            for (int k = 1; k < mfa_data.dom_dim; k++)
            {
                qcur = q[k];
                tsz = di.t[k-1].size();
                for (int m = 0, id = 0; m < tsz; m += qcur, id++)
                {
                    di.t[k][id] = di.N[k][0] * di.t[k-1][m];
                    for (int l = 1; l < qcur; l++)
                    {
                        di.t[k][id] += di.N[k][l] * di.t[k-1][m + l];
                    }
                }
            }

            out_pt(0) = di.t[mfa_data.dom_dim - 1][0];
        }

        // compute a point from a NURBS curve at a given parameter value
        // this version takes a temporary set of control points for one curve only rather than
        // reading full n-d set of control points from the mfa
        // algorithm 4.1, Piegl & Tiller (P&T) p.124
        void CurvePt(
                int                             cur_dim,        // current dimension
                T                               param,          // parameter value of desired point
                const MatrixX<T>&               temp_ctrl,      // temporary control points
                const VectorX<T>&               temp_weights,   // weights associate with temporary control points
                const TensorProduct<T>&         tensor,         // current tensor product
                VectorX<T>&                     out_pt)         // (output) point
        {
            int span   = mfa_data.tmesh.FindSpan(cur_dim, param, tensor);
            MatrixX<T> N = MatrixX<T>::Zero(1, temp_ctrl.rows());// basis coefficients

#if defined(MFA_TMESH) || defined(MFA_OVERLAYS)                 // tmesh version

            mfa_data.BasisFuns(cur_dim, param, span, N, 0);

#else                                                           // original version for one tensor product

            mfa_data.OrigBasisFuns(cur_dim, param, span, N, 0);

#endif
            out_pt = VectorX<T>::Zero(temp_ctrl.cols());        // initializes and resizes

            for (int j = 0; j <= mfa_data.p(cur_dim); j++)
                out_pt += N(0, j + span - mfa_data.p(cur_dim)) *
                    temp_ctrl.row(span - mfa_data.p(cur_dim) + j) *
                    temp_weights(span - mfa_data.p(cur_dim) + j);

            // compute the denominator of the rational curve point and divide by it
            // sum of element-wise multiplication requires transpose so that both arrays are same shape
            // (rows in this case), otherwise eigen cannot multiply them
            T denom = (N.row(0).cwiseProduct(temp_weights.transpose())).sum();
            out_pt /= denom;
        }

    public:
        // Writes collocation matrix N to a file in triplet format (row-major order)
        void dumpCollocationMatrix(PointSet<T>& ps, string name = "")
        {
            string filename = "N_decode" + name + ".txt";

            if (verbose >= 2)
            {
                fmt::print(stderr, "DEBUG: Decoder: Dumping collocation matrix to {}\n", filename);
            }

            if (ps.is_structured())
            {
                fmt::print(stderr, "WARNING: dumpCollocationMatrix is not yet supported for structured PointSets.\n");
                fmt::print(stderr, "         Skipping dumpCollocationMatrix.\n");
                return;
            }

            std::ofstream os;
            os.open(filename);

            const TensorProduct<T>& t = mfa_data.tmesh.tensor_prods[0];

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
            VectorX<T> param(ps.dom_dim);
            for (auto ps_it = ps.begin(), ps_end = ps.end(); ps_it != ps_end; ++ps_it)
            {
                ps_it.params(param);

                // Compute basis functions at point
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
                        int row = ps_it.idx();
                        int col = ctrl_idx_full;
                        fmt::print(os, "{} {} {}\n", row, col, coeff_prod);
                    }

                    ctrl_vol_iter.incr_iter();
                }
            }

            os.close();

            return;
        }
    };
}

#endif

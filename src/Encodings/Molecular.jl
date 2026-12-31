export checkSpinSectoredEnc, formatSpinSectoredEnc, PairedOrder, NormalOrder, 
       NBodyOrdering, gen1BodyOperatorSum, genNBodyOperatorSum, encodeElecHam

public genNBodyOperator, formatMolecularInteData

"""
    checkSpinSectoredEnc(enc::NTuple{2, Pair{<:AbstractVector{<:PauliSum}, 
                                             <:AbstractVector{<:PauliSum}}}, 
                         explicitError::Bool=false) -> 
    Bool

Return `true` if the two Dirac fermionic encodings in `enc` can jointly serve as the two 
spin sectors of one composite fermionic encoding. Specifically, these two sector encodings 
must obey all the following conditions:
- They must cover disjoint sets of fermionic modes
- Each sector must pair equal numbers of annihilation and creation operators
- The concatenation of the two sectors must form a valid Dirac fermionic encoding (verified 
  via [`checkDiracEnc`](@ref)).

If any condition fails, `checkSpinSectoredEnc` returns `false`, or throws an error when 
`explicitError` is set to `true`.
"""
function checkSpinSectoredEnc(enc::NTuple{2, PairwiseSumEnc}, 
                              explicitError::Bool=false)::Bool
    sec1Enc, sec2Enc = enc
    if sec1Enc === sec2Enc || sec1Enc == sec2Enc
        if explicitError
            throw(ArgumentError("The two elements of `enc` should not be equal, as they "*
                                "correspond to separate spin sectors."))
        else
            false
        end
    else
        for (encLocal, title) in ((sec1Enc, "sec1Enc"), (sec2Enc, "sec2Enc"))
            if length(encLocal.first) != length(encLocal.second)
                if explicitError
                    throw(ArgumentError("`$title.first` should have the same length as "*
                                        "`$title.second`."))
                else
                    return false
                end
            end
        end
        compEnc = vcat(sec1Enc.first, sec2Enc.first) => vcat(sec1Enc.second, sec2Enc.second)
        checkDiracEnc(compEnc, explicitError)
    end
end


"""
    formatSpinSectoredEnc(enc::Pair{<:AbstractVector{<:PauliSum}, 
                                    <:AbstractVector{<:PauliSum}}, 
                          spinOrbNumPair::NTuple{2, Integer}, checkEncoding::Bool=true) -> 
    NTuple{2, Pair{<:AbstractVector{<:PauliSum}, <:AbstractVector{<:PauliSum}}}

Split a Dirac fermionic encoding `enc` into a pair of (spin-1/2) spin-sectored encodings, 
assigning its first `spinOrbNumPair[begin]` modes to the first (spin) sector and the 
following `spinOrbNumPair[end]` modes to the second (spin) sector; any remaining modes of 
`enc` belong to neither sector. Both elements of `spinOrbNumPair` must be non-negative, and 
`enc` must contain at least `sum(spinOrbNumPair)` modes. `enc` is checked for its validity 
as an encoding via [`checkDiracEnc`](@ref) when `checkEncoding=true`. The returned sector 
encodings are **views** into `enc`, so they share its underlying encoding operators.
"""
function formatSpinSectoredEnc(enc::PairwiseSumEnc, spinOrbNumPair::NTuple{2, Integer}, 
                               checkEncoding::Bool=true)
    checkEncoding && checkDiracEnc(enc, true)
    nOp = length(enc.first)
    if any(x->x<0, spinOrbNumPair)
        throw(DomainError(spinOrbNumPair, "Both elements in `spinOrbNumPair` should be "*
                                          "non-negative."))
    end
    nSpinOrb = sum(spinOrbNumPair)
    nOp < nSpinOrb && throw(ArgumentError("`enc` must support at least $nSpinOrb modes."))

    annOps, creOps = enc
    s1 = first(spinOrbNumPair)
    s2 = nOp - nSpinOrb
    spin1Enc = (@view annOps[ begin:(begin+s1-1)]) => (@view creOps[ begin:(begin+s1-1)])
    spin2Enc = (@view annOps[(begin+s1):(end-s2)]) => (@view creOps[(begin+s1):(end-s2)])
    (spin1Enc, spin2Enc)
end

"""
    formatSpinSectoredEnc(enc::NTuple{2, Pair{<:AbstractVector{<:PauliSum}, 
                                              <:AbstractVector{<:PauliSum}}}, 
                          spinOrbNumPair::NTuple{2, Integer}, checkEncoding::Bool=true) -> 
    NTuple{2, Pair{<:AbstractVector{<:PauliSum}, <:AbstractVector{<:PauliSum}}}

Return a pair of (spin-1/2) spin-sector encodings from `enc`, a pair of valid Dirac 
fermionic encodings, where the `i`-th returned sector is a **view** into exactly the first 
`spinOrbNumPair[begin+i-1]` modes of the `i`-th sector of `enc`. Therefore, the returned 
pair shares underlying encoding operators with `enc`, and the `i`-th sector of `enc` must 
contain at least `spinOrbNumPair[begin+i-1]` modes. The validity of `enc` is checked via 
[`checkSpinSectoredEnc`](@ref) when `checkEncoding=true`.
"""
function formatSpinSectoredEnc(enc::NTuple{2, PairwiseSumEnc}, 
                               spinOrbNumPair::NTuple{2, Integer}, checkEncoding::Bool=true)
    checkEncoding && checkSpinSectoredEnc(enc, true)

    map(spinOrbNumPair, enc, ("begin", "end")) do nOrb, sec, iName
        annOps, creOps = sec
        nOp = length(annOps)
        if nOp < nOrb
            throw(ArgumentError("`length(enc[$iName].first)=$nOp` should be no less than "*
                                "$nOrb."))
        end
        (@view annOps[ begin:(begin+nOrb-1)]) => (@view creOps[ begin:(begin+nOrb-1)])
    end
end


"""
    PairedOrder <: $(StructuredType|>repr)

The singleton format tag for the operator string ordering in which each particle's 
creation-annihilation operator pair stays adjacent: 

```math
\\hat{c}_{i_1} \\hat{a}_{j_1} \\, \\hat{c}_{i_2} \\hat{a}_{j_2}
\\cdots \\hat{c}_{i_N} \\hat{a}_{j_N},
```

where ``\\hat{c}_p = \\hat{a}_p^\\dagger`` for any mode ``p``; ``i_k`` and ``j_k`` 
(``1 \\le k \\le N``) are the modes of the creation and annihilation operators associated 
with the ``k``-th particle, respectively. The indexing layout of any associated coefficient 
tensor `inte` that matches this operator-string ordering is named the **index-pair layout**:

```math
\\mathtt{inte}[c_1, a_1, \\ldots, c_N, a_N]
\\leftrightarrow
\\hat{c}_{i_1} \\hat{a}_{j_1} \\, \\cdots \\hat{c}_{i_N} \\hat{a}_{j_N},
```

where the value of ``c_k`` (or ``a_k``) labels the mode ``i_k`` (or ``j_k``).
"""
struct PairedOrder <: StructuredType end #> (1', 1, 2', 2, ..., N', N)

"""
    NormalOrder <: $(StructuredType|>repr)

The singleton format tag for the normal ordering of a given operator string, which places 
every creation operator to the left of every annihilation operator: 

```math
\\hat{c}_{i_1} \\hat{c}_{i_2} \\cdots \\hat{c}_{i_N} \\,
\\hat{a}_{j_N} \\cdots \\hat{a}_{j_2} \\hat{a}_{j_1},
```

where ``\\hat{c}_p = \\hat{a}_p^\\dagger`` for any mode ``p``; ``i_k`` and ``j_k`` 
(``1 \\le k \\le N``) are the modes of the creation and annihilation operators of the 
``k``-th particle, respectively.
"""
struct NormalOrder <: StructuredType end #> (1', 2', ..., N', N, ..., 2, 1)

"""
    NBodyOrdering

The (type) union of [`PairedOrder`](@ref) and [`NormalOrder`](@ref). It is a type alias 
for the operator orderings supported by functions such as [`genNBodyOperatorSum`](@ref) 
and [`encodeElecHam`](@ref) (as the type constraint for argument `format`).
"""
const NBodyOrdering = Union{PairedOrder, NormalOrder}


"""
    genNBodyOperator(format::NBodyOrdering, 
                     enc::NTuple{2, Pair{<:AbstractVector{<:PauliSum}, 
                                         <:AbstractVector{<:PauliSum}}}, 
                     spinSecConfig::NTuple{N, Bool}, 
                     modeIdxConfig::NTuple{N, NTuple{2, Integer}}, 
                     checkEncoding::Bool=true) -> 
    PauliSum

Return a spin-1/2 `N`-particle operator monomial as the product of `PauliSum` provided by 
the input encoding `enc`. For the `k`-th particle (`1 <= k <= N`), 
`spinSecConfig[begin+k-1]` specifies its spin `sector` (`false` for the first element of 
`enc`, `true` for the second), and `(iCre, iAnn) = modeIdxConfig[begin+k-1]` specifies the 
modes ``i_k`` and ``j_k`` of its creation operator ``\\hat{c}_{i_k}`` and annihilation 
operator ``\\hat{a}_{j_k}`` within that `sector`, namely `sector.second[begin+iCre-1]` and 
`sector.first[begin+iAnn-1]`, respectively (with ``\\hat{c}_p = \\hat{a}_p^\\dagger`` for 
any mode ``p``). 

Additionally, `format` specifies the operator ordering of the monomial: 
[`PairedOrder`](@ref) produces the pairwise ordering 
``\\hat{c}_{i_1} \\hat{a}_{j_1} \\cdots \\hat{c}_{i_N} \\hat{a}_{j_N}`` (similar to the 
chemist notation for the indexing of two-body molecular integrals). The product is 
evaluated within each pair first and then from left to right across pairs. 
[`NormalOrder`](@ref) produces the normal ordering 
``\\hat{c}_{i_1} \\cdots \\hat{c}_{i_N} \\, \\hat{a}_{j_N} \\cdots \\hat{a}_{j_1}``. When 
`checkEncoding` is set to `true`, `enc` is validated via [`checkSpinSectoredEnc`](@ref) 
before the construction.
"""
function genNBodyOperator(format::NBodyOrdering, enc::NTuple{2, PairwiseSumEnc}, 
                          spinSecConfig::NonEmptyTuple{Bool, M}, 
                          modeIdxConfig::NonEmptyTuple{NTuple{2, Integer}, M}, 
                          checkEncoding::Bool=true)::PauliSum where {M}
    checkEncoding && checkSpinSectoredEnc(enc, true)
    sec1, sec2 = enc
    T = promote_type((getCoreDataType∘eltype)(sec1.first), 
                     (getCoreDataType∘eltype)(sec2.first), 
                     (getCoreDataType∘eltype)(sec1.second), 
                     (getCoreDataType∘eltype)(sec2.second))
    cache = genNBodyOperatorCache(format, T)
    genNBodyOperatorCore!(format, cache, enc, spinSecConfig, modeIdxConfig, false)
end

const NormalOrderOpCacheKey = Pair{Bool, NTuple{ 2, Pair{Bool, Int} }}


#> Computation grouping: (c_1*c_2)*(c_3*c_4)*...*(c_N*a_N)*...*(a_4*a_3)*(a_2*a_1);
#> Center pair (c_N*a_N) only appears when N is odd
function genNBodyOperatorCore!(::NormalOrder, 
                               poCache::AbstractDict{NormalOrderOpCacheKey, PauliSum{T}}, 
                               enc::NTuple{2, PairwiseSumEnc}, 
                               spinSecConfig::NonEmptyTuple{Bool, M}, 
                               modeIdxConfig::NonEmptyTuple{NTuple{2, Integer}, M}, 
                               checkEncoding::Bool=true
                               )::PauliSum{T} where {M, T<:SignedReal}
    checkEncoding && checkSpinSectoredEnc(enc, true)
    oddParticleNum = iseven(M)
    boundM = M - oddParticleNum

    if oddParticleNum || boundM < 0 #> The secondary check is technically decorative
        cenPInSec2 = last(spinSecConfig)
        iCreCenPar, iAnnCenPar = last(modeIdxConfig)
        secEnc = enc[begin+cenPInSec2]
        cenOpL = secEnc.second[begin+iCreCenPar-1]
        cenOpR = secEnc.first[begin+iAnnCenPar-1]
        centerProd = mul(T, cenOpL, cenOpR)
    end

    if boundM < 0
        centerProd
    else
        idsPair = (0:(+2):boundM, boundM:(-2):0)
        prodL, prodR = map((true, false), idsPair) do isCreOp, particleSeq
            mapfoldl((lOp, rOp)->mul(T, lOp, rOp), particleSeq) do p1Offset
                p2Offset = p1Offset + ifelse(isCreOp, +1, -1)
                p1InSec2 = spinSecConfig[begin+p1Offset]
                p2InSec2 = spinSecConfig[begin+p2Offset]
                 p1opIdx = modeIdxConfig[begin+p1Offset][end-isCreOp]
                 p2opIdx = modeIdxConfig[begin+p2Offset][end-isCreOp]
                get!(poCache, isCreOp=>(p1InSec2=>p1opIdx, p2InSec2=>p2opIdx)) do
                    p1Op = enc[begin+p1InSec2][begin+isCreOp][begin+p1opIdx-1]
                    p2Op = enc[begin+p2InSec2][begin+isCreOp][begin+p2opIdx-1]
                    mul(T, p1Op, p2Op)
                end
            end
        end

        if oddParticleNum
            mul(T, mul(T, prodL, centerProd), prodR)
        else
            mul(T, prodL, prodR)
        end
    end
end


const PairedOrderOpCacheKey = Pair{Bool, NTuple{2, Int}}


#> Computation grouping: (c_1*a_1)*(c_2*a_2)*...*(c_N*a_N)
function genNBodyOperatorCore!(::PairedOrder, 
                               poCache::AbstractDict{PairedOrderOpCacheKey, PauliSum{T}}, 
                               enc::NTuple{2, PairwiseSumEnc}, 
                               spinSecConfig::NonEmptyTuple{Bool, M}, 
                               modeIdxConfig::NonEmptyTuple{NTuple{2, Integer}, M}, 
                               checkEncoding::Bool=true
                               )::PauliSum{T} where {M, T<:SignedReal}
    checkEncoding && checkSpinSectoredEnc(enc, true)

    mapfoldl((a, b)->mul(T, a, b), zip(spinSecConfig, modeIdxConfig)) do (isSec2, idxPair)
        get!(poCache, isSec2=>idxPair) do
            ann, cre = enc[begin+isSec2]
            iCre, iAnn = idxPair
            mul(T, cre[begin+iCre-1], ann[begin+iAnn-1])
        end
    end
end

function genNBodyOperatorCache(::PairedOrder, ::Type{T}) where {T<:SignedReal}
    Dict{PairedOrderOpCacheKey, PauliSum{T}}()
end

function genNBodyOperatorCache(::NormalOrder, ::Type{T}) where {T<:SignedReal}
    Dict{NormalOrderOpCacheKey, PauliSum{T}}()
end


#> `spinSecConfig[begin+p-1]` specifies the spin sector (whether it is spin-two) for pair 
#> of axes `(2p-1, 2p)`, and `iModeRange[begin+p-1]` specifies the corresponding mode range.
function getOrbSecLabel(spinSecConfig::NonEmptyTuple{Bool, M}, 
                        iModeRange::Pair{<:NonEmptyTuple{Integer, M}, 
                                         <:NonEmptyTuple{Integer, M}}) where {M}
    iStart, iFinal = iModeRange #> The one-based indices with respect to the encoding frame
    buffer = ntuple(_->0, Val(M+1))
    header = 0

    @inbounds for offset in 0:M
        posStart = iStart[begin+offset]
        posFinal = iFinal[begin+offset]
        if posStart < 1 #> `posStart` is lower bounded, but not `posFinal`, e.g., `1:-1`
            throw(DomainError(posStart, "`iModeRange.first[begin+$offset]` should be "*
                                        "positive."))
        end
        key = (spinSecConfig[begin+offset], posStart, posFinal)
        matchedIdx = 0

        for i in 1:offset
            keyLabeled = (spinSecConfig[begin+i-1], iStart[begin+i-1], iFinal[begin+i-1])

            if key == keyLabeled
                matchedIdx = i
                break
            end
        end

        label = iszero(matchedIdx) ? (header += 1) : buffer[begin+matchedIdx-1]
        buffer = buffer .+ ntuple(j->ifelse(j==offset+1, label, 0), Val(M+1))
    end

    buffer
end


"""
    genNBodyOperatorSum(format::NBodyOrdering, 
                        enc::NTuple{2, Pair{<:AbstractVector{<:PauliSum}, 
                                            <:AbstractVector{<:PauliSum}}}, 
                        orbInte::AbstractArray{C, D}, spinSecConfig::NTuple{N, Bool}, 
                        iModeStart::NTuple{N, Integer}=ntuple(_->1, Val(N)); 
                        particleExch::Bool=true, 
                        hermiticity::Bool=true, 
                        idxPairSymm::NTuple{N, Bool}=ntuple(_->false, Val(N)), 
                        checkInput::Bool=true) where 
                       {T<:SignedReal, C<:Union{Complex{T}, T}, D, N} -> 
    PauliSum

Return a spin-1/2 `N`-particle operator summation as the linear combination of products of 
`PauliSum` provided by the input encoding `enc`. The linear coefficients of the `PauliSum` 
products are specified by the `N`-particle integral tensor `orbInte` (`D == 2N`), whose 
axes follow the index-pair layout: axes `(2k-1, 2k)` host the index pair ``(c_k, a_k)`` of 
the `k`-th particle (`1 <= k <= N`), where ``c_k`` and ``a_k`` respectively label the modes 
of its creation and annihilation operators. Specifically, the index ``c_k`` (or ``a_k``) is 
incremented by `iModeStart[begin+k-1] - 1` to give the mode (index) of the corresponding 
operator in the spin sector specified by `spinSecConfig[begin+k-1]`. Subsequently, the 
returned summation is evaluated as 

    prefactor * sum(orbInte[idx] * monomial(idx) for idx in CartesianIndices(orbInte))

where each `monomial(idx)` is generated by [`genNBodyOperator`](@ref) in the operator 
ordering determined by `format`; the value of `prefactor` is set based on `particleExch` 
following two validation protocols:

- `particleExch=true`: the core operator underlying the integration expression for 
  `orbInte` is asserted to be invariant under exchanging the particle coordinates of the 
  many-particle wavefunctions it acts on. Consequently, particles sharing both the same 
  spin sector and the same mode window (range of modes indexing a subset of mode operators 
  in `enc`) form interchangeable classes. Accordingly, `prefactor` is set to the inverse of 
  the product of the class-size factorials, compensating the over-counting of unordered 
  particle selections by ordered indices in the summation. Simultaneously, the axes of 
  `orbInte` that are associated with the same spin sectors but different mode windows must 
  occupy disjoint windows (i.e., no partially shared mode indices are allowed). 
  When `checkInput=true`, the consistency between the index-pair exchange symmetry of 
  `orbInte` and the (index pairs for the) interchangeable classes determined by 
  `spinSecConfig` and `iModeStart`, is checked.

- `particleExch=false`: every entry of `orbInte` is the literal coefficient of its 
  monomial, meaning `prefactor` is fixed at `1`, and no exchange symmetry is validated for 
  `orbInte` or assumed for its underlying operator. As a result, tensor elements with 
  distinct indices may be added together to be associated with the same operator monomial 
  (after reforming them in the canonical form), e.g., for any two distinct modes ``i`` and 
  ``j``: 
  ```math
    \\hat{c}_i \\hat{c}_j \\hat{a}_j \\hat{a}_i = 
    \\hat{c}_j \\hat{c}_i \\hat{a}_i \\hat{a}_j.
  ```

Aside from `particleExch`, there are two more optional keyword arguments that are used to 
validate the structure of `orbInte` when `checkInput=true`: 

- `hermiticity=true`: `orbInte` must have pairwise Hermiticity (checked via 
  [`checkInteHermiticity`](@ref)). Under `particleExch=true`, this Hermiticity 
  guarantees the Hermiticity of the returned operator summation; under 
  `particleExch=false`, it only guarantees the same operator-summation Hermiticity when 
  `format = NormalOrder()`.

- `idxPairSymm[begin+k-1]=true`: `orbInte` must have index-pair transposition symmetry for 
  the `k`-th particle (checked via [`checkIntePairTransposition`](@ref)).

!!! info
    `orbInte` must have a concrete element type `C`, even with `checkInput=false`. 
    When `checkInput` is set to `true`, `enc` is also checked via 
    [`checkSpinSectoredEnc`](@ref), and each mode window is checked against the capacity of 
    its sector in `enc`.

!!! note "Deterministic coefficient accumulation"
    The coefficient associated with each Pauli string in the returned `PauliSum` is 
    accumulated over all of its contributions (at most one per non-zero element of 
    `orbInte`) by a single [Neumaier summation](https://doi.org/10.1002/zamm.19740540106) 
    in a fixed traversal order of `orbInte`, and only then are the terms (each is a pair of 
    a Pauli string with the accumulated coefficient) encapsulated by a `PauliSum` in the 
    canonical form.
"""
function genNBodyOperatorSum(format::NBodyOrdering, enc::NTuple{2, PairwiseSumEnc}, 
                             orbInte::AbstractArray{T, D}, 
                             spinSecConfig::NonEmptyTuple{Bool, M}, 
                             iModeStart::NonEmptyTuple{Integer, M}=ntuple(_->1, Val(M+1)); 
                             particleExch::Bool=true, 
                             hermiticity::Bool=true, 
                             idxPairSymm::NonEmptyTuple{Bool, M}=
                                          ntuple(_->false, Val(M+1)), 
                             checkInput::Bool=true) where {T<:SRealOrComplex, D, M}
    checkConcreteType(T; explicitError=true)
    realT = (typeof∘inv∘one∘real)(T)
    cache = PauliTermDict{realT}()
    growNBodyOperators!(cache, format, enc, orbInte, spinSecConfig, iModeStart; 
                        particleExch, hermiticity, idxPairSymm, checkInput)
    combinePauliTerms!(cache)
end

#> Core routine of `genNBodyOperatorSum`: from-second-to-last arguments are the same.
function growNBodyOperators!(termCache::PauliTermDict{T}, 
                             format::NBodyOrdering, enc::NTuple{2, PairwiseSumEnc}, 
                             orbInte::AbstractArray{<:SRealOrComplex, D}, 
                             spinSecConfig::NonEmptyTuple{Bool, M}, 
                             iModeStart::NonEmptyTuple{Integer, M}=ntuple(_->1, Val(M+1)); 
                             particleExch::Bool=true, 
                             hermiticity::Bool=true, 
                             idxPairSymm::NonEmptyTuple{Bool, M}=
                                          ntuple(_->false, Val(M+1)), 
                             checkInput::Bool=true) where {T<:SignedReal, D, M}
    N = M + 1
    D == 2N || throw(ArgumentError("`ndims(orbInte)` must equal `2M+2==$(2N)`."))
    for (p, iStart) in enumerate(iModeStart)
        if iStart < 1
            throw(DomainError(iStart, "`iModeStart[begin+$(p-1)]` should be positive."))
        end
    end
    iModeFinal = ntuple(i->size(orbInte, 2i-1)-1, Val(N)) .+ iModeStart
    orbSecLabel = getOrbSecLabel(spinSecConfig, iModeStart=>iModeFinal)

    if particleExch
        for q in 2:N, p in 1:(q-1)
            if spinSecConfig[begin+p-1] == spinSecConfig[begin+q-1] &&
                 orbSecLabel[begin+p-1] !=   orbSecLabel[begin+q-1]
                pHead, pTail = iModeStart[begin+p-1], iModeFinal[begin+p-1]
                qHead, qTail = iModeStart[begin+q-1], iModeFinal[begin+q-1]
                if max(pHead, qHead) <= min(pTail, qTail)
                    throw(ArgumentError("Particles `$p` and `$q` have different mode "*
                                        "(index) windows, $(pHead:pTail) and "*
                                        "$(qHead:qTail), under the same spin sector. "*
                                        "When `particleExch=true`, these two windows "*
                                        "should have no index overlap."))
                end
            end
        end
    end

    if checkInput
        checkSpinSectoredEnc(enc, true)
        inteShape = size(orbInte)
        orbSecExtents = ntuple(i->inteShape[begin+2i-2], Val(N))

        checkNBodyInteTensor(orbInte, orbSecExtents, orbSecLabel, idxPairSymm, true; 
                             particleExch, hermiticity)

        #> After the shape of `orbInte` is verified to be consistent with `orbSecExtents`
        for (n, isSec2, idx) in zip(1:N, spinSecConfig, eachindex(iModeStart))
            iStart = iModeStart[idx]
            modeCount = length(enc[begin+isSec2].first)
            windowSize = modeCount - toBitIntData(Int, iStart, :iStart) + 1
            nOrb = orbSecExtents[begin+n-1]
            if windowSize < 1
                throw(ArgumentError("`iModeStart[$idx]` should not exceed the mode count "*
                                    "of `enc[begin+$isSec2]`: $modeCount."))
            elseif nOrb > windowSize
                throw(ArgumentError("The window size (bounded by `iModeStart[$idx]`) for "*
                                    "`enc` is $windowSize. It is not large enough to be "*
                                    "associated with the $n-th axis of `orbInte`, which "*
                                    "has an extent of $nOrb."))
            end
        end
    end

    encOpCache = genNBodyOperatorCache(format, T)
    prefactor = one(T)
    if particleExch
        for c in 1:maximum(orbSecLabel)
            prefactor /= (T∘factorial∘count)(isequal(c), orbSecLabel)
        end
    end
    iFirstAxial = map(first, axes(orbInte))
    addedCount = 0

    for carteIdx in CartesianIndices(orbInte)
        inteCoeff = orbInte[carteIdx]
        iszero(inteCoeff) && continue

        offsetTuple = Tuple(carteIdx) .- iFirstAxial
        iPairs = map(ntuple(identity, Val(N)), iModeStart) do i, iStart
            (iStart, iStart) .+ (offsetTuple[begin+2i-2], offsetTuple[begin+2i-1])
        end

        op = genNBodyOperatorCore!(format, encOpCache, enc, spinSecConfig, iPairs, false)

        for (term, encCoeff) in zip(op.str, op.coeff)
            termCoeff = prefactor * encCoeff * inteCoeff
            updateNeuAccumulator!(termCache, term=>termCoeff) && (addedCount += 1)
        end
    end

    addedCount
end

"""
    gen1BodyOperatorSum(oneSecEnc::Pair{<:AbstractVector{<:PauliSum}, 
                                        <:AbstractVector{<:PauliSum}}, 
                        orbInte::AbstractMatrix{C}, iModeStart::Integer=1; 
                        hermiticity::Bool=true, idxPairSymm::Bool=false, 
                        checkInput::Bool=true
                        ) where {T<:SignedReal, C<:Union{Complex{T}, T}} -> 
    PauliSum

Return a one-particle operator summation as the linear combination of products of 
`PauliSum` provided by the input encoding `oneSecEnc`. The linear coefficients of the 
`PauliSum` products are specified by the one-particle integral matrix `orbInte`, whose 
element at the (one-based) index pair `(i, j)` is the coefficient of the product of the 
creation operator `oneSecEnc.second[begin+iModeStart+i-2]` and the annihilation operator 
`oneSecEnc.first[begin+iModeStart+j-2]`.

`orbInte` must have a concrete element type `C`, even with `checkInput=false`.

This function is a specialization of [`genNBodyOperatorSum`](@ref) in the case of `N=1`, 
for which the two operator orderings, [`PairedOrder`](@ref) and [`NormalOrder`](@ref), 
coincide. When `checkInput` is set to `true`, `oneSecEnc` is validated via 
[`checkDiracEnc`](@ref), the mode window (see docstring for `genNBodyOperatorSum` for more 
details) is checked against the capacity of `oneSecEnc`, and the symmetries of `orbInte` 
(as well as the resulting operator summation) asserted by `hermiticity` and `idxPairSymm` 
are verified via [`checkNBodyInteTensor`](@ref).
"""
function gen1BodyOperatorSum(oneSecEnc::PairwiseSumEnc, orbInte::AbstractMatrix{T}, 
                             iModeStart::Integer=1; hermiticity::Bool=true, 
                             idxPairSymm::Bool=false, checkInput::Bool=true) where 
                            {T<:SRealOrComplex}
    checkConcreteType(T; explicitError=true)
    idxPairSymm = (idxPairSymm,)

    if checkInput
        checkDiracEnc(oneSecEnc, true)

        nOrb = size(orbInte, 1)
        checkNBodyInteTensor(orbInte, (nOrb,), (1,), idxPairSymm, true; hermiticity)

        modeCount = length(oneSecEnc.first)
        windowSize = modeCount - toBitIntData(Int, iModeStart, :iModeStart) + 1
        if windowSize < 1
            throw(ArgumentError("`iModeStart` should not exceed the mode count of "*
                                "`oneSecEnc`: $modeCount."))
        elseif nOrb > windowSize
            throw(ArgumentError("The window size (bounded by `iModeStart`) for "*
                                "`oneSecEnc` is $windowSize. It is not large enough to be "*
                                "associated with the first axis of `orbInte`, which has "*
                                "an extent of $nOrb."))
        end
    end

    genNBodyOperatorSum(PairedOrder(), (oneSecEnc, oneSecEnc), orbInte, (false,), 
                        (iModeStart,); hermiticity, idxPairSymm, checkInput=false)
end


const MolInteTensor1B2B{T<:SRealOrComplex, 
                        T1<:AbstractMatrix{T}, T2<:AbstractArray{T, 4}} = Tuple{T1, T2}

const OptSpinSectoredEnc = Union{NTuple{2, PairwiseSumEnc}, PairwiseSumEnc}

"""
    encodeElecHam(format::NBodyOrdering, 
                  enc::Union{NTuple{2, Pair{<:AbstractVector{<:PauliSum}, 
                                            <:AbstractVector{<:PauliSum}}}, 
                             Pair{<:AbstractVector{<:PauliSum}, 
                                  <:AbstractVector{<:PauliSum}}}, 
                  inte1B2BSpin1::Tuple{AbstractMatrix{C}, AbstractArray{C, 4}}, 
                  inte1B2BSpin2::Tuple{AbstractMatrix{C}, AbstractArray{C, 4}}, 
                  inte2BCross::AbstractArray{C, 4}, checkEncoding::Bool=true; 
                  hermiticity::Bool=true, 
                  idxPairSymm::NTuple{2, Bool}=ntuple(_->(hermiticity && C<:Real), 2)
                  ) where {T<:SignedReal, C<:Union{Complex{T}, T}} -> 
    PauliSum

Return a `PauliSum`-based encoding (representation) of the molecular electronic 
Hamiltonian 

```math
\\hat{H}_{\\mathrm{elec}} = \\sum_s \\hat{H}_s
+ \\sum_{i,j,k,l} \\mathtt{inte2BCross}[i,j,k,l] \\,
\\hat{c}_{i,1} \\hat{c}_{k,2} \\hat{a}_{l,2} \\hat{a}_{j,1},
```

where ``\\hat{c}_{i,s} = \\hat{a}_{i,s}^\\dagger`` is the Dirac creation operator for 
mode `i` in spin sector `s`, represented by products of single-mode fermionic operators 
from the input encoding `enc` reordered by 
[`formatSpinSectoredEnc(enc)`](@ref `formatSpinSectoredEnc`) whose validity checking is 
controlled by the same-named argument `checkEncoding`; `inte2BCross` is the 
cross-spin-sector two-body spatial molecular integral tensor and ``\\hat{H}_s`` is a 
per-spin-sector Hamiltonian fragment

```math
\\hat{H}_s = \\sum_{i,j} h^{(1)}_s[i,j] \\, \\hat{c}_{i,s} \\hat{a}_{j,s}
+ \\frac{1}{2} \\sum_{i,j,k,l} h^{(2)}_s[i,j,k,l] \\,
\\hat{c}_{i,s} \\hat{c}_{k,s} \\hat{a}_{l,s} \\hat{a}_{j,s},
```

with ``h^{(1)}_s`` and ``h^{(2)}_s`` respectively denoting the one-body and two-body 
tensors of per-spin-sector molecular integrals at different values of ``s``: 

- ``s = 1``: `first(inte1B2BSpin1)`, `last(inte1B2BSpin1)`

- ``s = 2``: `first(inte1B2BSpin2)`, `last(inte1B2BSpin2)`

Both per-spin-sector two-body tensors, as well as `inte2BCross`, follow the index-pair 
layout (i.e., the Chemist notation for two-body molecular integrals); the numbers of 
spatial-orbital modes per spin sector, `nMode1` and `nMode2`, are inferred from 
`size(inte2BCross) == (nMode1, nMode1, nMode2, nMode2)`. Hence, the per-spin-sector 
tensors must match these counts, whereas the total number of spin-orbital modes covered by 
`enc` can exceed `nMode1 + nMode2`. 

# Deciding the ordering of two-body terms

The form of the two-body terms in ``\\hat{H}_{\\mathrm{elec}}`` (as well as in 
``\\hat{H}_s``) described above, 

```math
\\hat{c}_{i,s_1} \\hat{c}_{k,s_2} \\hat{a}_{l,s_2} \\hat{a}_{j,s_1},
```

follows the normal ordering convention, which can be enforced upon the returned encoding by 
setting `format = NormalOrder()`. Alternatively, `format = PairedOrder()` encodes the 
two-body term in the form (associated with the same two-body tensor)

```math
\\hat{c}_{i,s_1} \\hat{a}_{j,s_1} \\hat{c}_{k,s_2} \\hat{a}_{l,s_2}.
```

Consequently, for the resulting encoding to represent the same electronic Hamiltonian, the 
coefficient matrix for the one-body terms (``\\hat{c}_{i,s} \\hat{a}_{j,s}``) can no 
longer directly be the one-body tensor (e.g., `first(inte1B2BSpin1)`), but is obtained by 
subtracting a correction matrix, whose ``(i, j)`` element is 

```math
\\frac{1}{2} \\sum_k h^{(2)}_s[i, k, k, j],
```

from the one-body tensor. This correction is carried out automatically 
(via [`formatMolecularInteData`](@ref)) when `format = PairedOrder()`, hence 
`encodeElecHam` always returns an equivalent encoding for the same input molecular integral 
tensors (i.e., preserving the eigenspectrum of the underlying electronic Hamiltonian) 
regardless of the value of `format`.

!!! note "Deterministic coefficient accumulation"
    Same as how the Pauli-term coefficients are collected by [`genNBodyOperatorSum`](@ref), 
    the one-body and two-body terms of both spin sectors and the cross-sector two-body 
    terms share one coefficient accumulator, so the coefficient of each Pauli term in the 
    returned `PauliSum` is obtained from a single compensated summation over all of its 
    contributions in the Hamiltonian.

# Shorthand method

    encodeElecHam(format::NBodyOrdering, 
                  enc::Union{NTuple{2, Pair{<:AbstractVector{<:PauliSum}, 
                                            <:AbstractVector{<:PauliSum}}}, 
                             Pair{<:AbstractVector{<:PauliSum}, 
                                  <:AbstractVector{<:PauliSum}}}, 
                  orbInte1B2B::Tuple{AbstractMatrix{C}, AbstractArray{C, 4}}, 
                  checkEncoding::Bool=true; 
                  hermiticity::Bool=true, 
                  idxPairSymm::NTuple{2, Bool}=ntuple(_->(hermiticity && C<:Real), 2)
                  ) where {T<:SignedReal, C<:Union{Complex{T}, T}} -> 
    PauliSum

The single-set form encodes both spin sectors and their coupling from one shared 
spatial-orbital tensor pair `orbInte1B2B`, i.e., shorthand for 

    encodeElecHam(format, enc, orbInte1B2B, orbInte1B2B, last(orbInte1B2B), 
                  checkEncoding; hermiticity, idxPairSymm)

In both forms, all input integral tensors must share a concrete element type `C`.

# Symmetry assertion
In both method signatures of `encodeElecHam`, keyword argument `hermiticity` (`true` by 
default) asserts the pairwise Hermiticity of all the input integral tensors (from 
`inte1B2BSpin1`, from `inte1B2BSpin2`, and `inte2BCross`), and each element of 
`idxPairSymm` asserts the index-pair transposition symmetry in each spin sector for these 
tensors, which is imposed by the default value of `idxPairSymm` exactly when the tensors 
are real and pairwise Hermitian, matching the symmetry of real spatial orbitals under the 
Coulomb interaction. As a result, `encodeElecHam` (with default argument values) assumes 
that the input per-spin-sector two-body tensors hold an eight-fold symmetry (two-fold 
particle-exchange times four-fold index-pair transposition) as long as their elements are 
all real.
"""
function encodeElecHam(format::NBodyOrdering, enc::OptSpinSectoredEnc, 
                       inte1B2BSpin1::MolInteTensor1B2B{T}, 
                       inte1B2BSpin2::MolInteTensor1B2B{T}, 
                       inte2BCross::AbstractArray{T, 4}, 
                       checkEncoding::Bool=true; 
                       hermiticity::Bool=true, 
                       idxPairSymm::NTuple{2, Bool}=ntuple(_->(hermiticity && T<:Real), 2)
                       ) where {T<:SRealOrComplex}
    checkConcreteType(T; explicitError=true)
    nOrbSpin1, nOrbSpin2 = size.(Ref(inte2BCross), (1, 3))
    crossERIShape = (nOrbSpin1, nOrbSpin1, nOrbSpin2, nOrbSpin2)
    if size(inte2BCross) != crossERIShape
        throw(ArgumentError("The size of `inte2BCross` should be $crossERIShape."))
    end

    checkInput = false
    secEnc = formatSpinSectoredEnc(enc, (nOrbSpin1, nOrbSpin2), checkEncoding)
    inte1BSpin1, inte2BSpin1 = formatMolecularInteData(
        format, inte1B2BSpin1, nOrbSpin1; idxPairSymm=first(idxPairSymm), hermiticity)
    inte1BSpin2, inte2BSpin2 = formatMolecularInteData(
        format, inte1B2BSpin2, nOrbSpin2; idxPairSymm=last(idxPairSymm),  hermiticity)

    #> Check cross-sector two-body integrals. Skipping is safe only when all three
    #> tensors are the equal arrays. Here we use the stricter (but faster) egal comparison 
    #> which relies on `formatMolecularInteData` returning `last(inteData)` un-copied.
    if !(inte2BCross === inte2BSpin1 === inte2BSpin2)
        checkNBodyInteTensor(inte2BCross, (nOrbSpin1, nOrbSpin2), (1, 2), idxPairSymm, 
                             true; hermiticity)
    end

    realT = (typeof∘inv∘one∘real)(T)
    cache = PauliTermDict{realT}()
    sec1Symm, sec2Symm = idxPairSymm

    growNBodyOperators!(cache, PairedOrder(), secEnc, inte1BSpin1, (false,); 
                        hermiticity, idxPairSymm=(sec1Symm,), checkInput)
    growNBodyOperators!(cache, PairedOrder(), secEnc, inte1BSpin2, (true ,); 
                        hermiticity, idxPairSymm=(sec2Symm,), checkInput)

    growNBodyOperators!(cache, format, secEnc, inte2BSpin1, (false, false); 
                        hermiticity, idxPairSymm=(sec1Symm, sec1Symm), checkInput)
    growNBodyOperators!(cache, format, secEnc, inte2BSpin2, (true , true ); 
                        hermiticity, idxPairSymm=(sec2Symm, sec2Symm), checkInput)
    growNBodyOperators!(cache, format, secEnc, inte2BCross, (false, true ); 
                        hermiticity, idxPairSymm, checkInput)

    combinePauliTerms!(cache)
end

encodeElecHam(format::NBodyOrdering, enc::OptSpinSectoredEnc, 
              orbInte1B2B::MolInteTensor1B2B{T}, checkEncoding::Bool=true; 
              hermiticity::Bool=true, 
              idxPairSymm::NTuple{2, Bool}=ntuple(_->(hermiticity && T<:Real), 2)) where 
             {T<:SRealOrComplex} = 
encodeElecHam(format, enc, orbInte1B2B, orbInte1B2B, last(orbInte1B2B), checkEncoding; 
              hermiticity, idxPairSymm)


"""
    formatMolecularInteData(::NormalOrder, 
                            inteData::Tuple{AbstractMatrix{C}, AbstractArray{C, 4}}, 
                            nOrbital::Integer=size(first(inteData), 1); 
                            hermiticity::Bool=true, 
                            idxPairSymm::Bool=(hermiticity && C<:Real)) where 
                           {T<:SignedReal, C<:Union{Complex{T}, T}} -> 
    Tuple{AbstractMatrix{C}, AbstractArray{C, 4}}

Validate the format of molecular integrals (`first(inteData)` as the one-body matrix and 
`last(inteData)` as the two-body tensor) of a single spin sector and return `inteData` 
unchanged to comply with the coefficient requirement for a second-quantized molecular 
electronic Hamiltonian under the `NormalOrder` format. The two arrays must share a concrete 
element type `C`.

`nOrbital` sets the number of (spatial) orbitals in the sector to constrain the sizes of 
tensors in `inteData` via [`checkNBodyInteTensor`](@ref), which also takes in `hermiticity` 
and `idxPairSymm` as the values for the symmetry-assertion arguments with the same names, 
respectively. Since one spin sector draws on a single spatial-orbital set, `idxPairSymm` 
applies to the index pairs of both tensors; its default value asserts the index-pair 
transposition symmetry exactly when the tensors are real and pairwise Hermitian, matching 
the symmetry of real spatial orbitals under the Coulomb interaction.
"""
function formatMolecularInteData(::NormalOrder, inteData::MolInteTensor1B2B{T}, 
                                 nOrbital::Integer=size(first(inteData), 1); 
                                 hermiticity::Bool=true, 
                                 idxPairSymm::Bool=(hermiticity && T<:Real)) where 
                                {T<:SRealOrComplex}
    checkConcreteType(T; explicitError=true)
    inte1B, inte2B = inteData
    nOrbPair = (nOrbital, nOrbital)
    oneBodyPairSymm = (idxPairSymm,)
    twoBodyPairSymm = (idxPairSymm, idxPairSymm)

    checkNBodyInteTensor(inte1B, (nOrbital,), (1,  ), oneBodyPairSymm, true; hermiticity)
    checkNBodyInteTensor(inte2B,  nOrbPair,   (1, 1), twoBodyPairSymm, true; hermiticity)

    inteData
end

"""
    formatMolecularInteData(::PairedOrder, 
                            inteData::Tuple{AbstractMatrix{C}, AbstractArray{C, 4}}, 
                            nOrbital::Integer=size(first(inteData), 1); 
                            hermiticity::Bool=true, 
                            idxPairSymm::Bool=(hermiticity && C<:Real)) where 
                            {T<:SignedReal, C<:Union{Complex{T}, T}} -> 
    Tuple{AbstractMatrix, AbstractArray{C, 4}}

Validate the format of molecular integrals (`first(inteData)` as the one-body matrix and 
`last(inteData)` as the two-body tensor) of a single spin sector and return integral data 
`(newInte1B, last(inteData))` that comply with the coefficient requirement for a 
second-quantized molecular electronic Hamiltonian under the `PairedOrder` format. The two 
input arrays must share a concrete element type `C`.

`nOrbital` sets the number of (spatial) orbitals in the sector to constrain the sizes of 
tensors in `inteData` via [`checkNBodyInteTensor`](@ref), which also takes in `hermiticity` 
and `idxPairSymm` as the values for the symmetry-assertion arguments with the same names, 
respectively. Since one spin sector draws on a single spatial-orbital set, `idxPairSymm` 
applies to the index pairs of both tensors; its default value asserts the index-pair 
transposition symmetry exactly when the tensors are real and pairwise Hermitian, matching 
the symmetry of real spatial orbitals under the Coulomb interaction.

## Reformatted one-body integrals
The first element of the returned integral data, `newInte1B`, is the result of subtracting 
the coefficient matrix of a specific two-index two-body term in the Hamiltonian under the 
`PairedOrder` format from `first(inteData)`:

    newInte1B[i, j] == 
    first(inteData)[i, j] - (1/2) * sum(last(inteData)[i, k, k, j] for k in 1:nOrbital)

This correction on the one-body matrix derives from the two-body operator monomial identity 

```math
\\hat{c}_i \\hat{a}_j \\hat{c}_k \\hat{a}_l
= \\hat{c}_i \\hat{c}_k \\hat{a}_l \\hat{a}_j + \\delta_{jk} \\, \\hat{c}_i \\hat{a}_l
```

so that assembling the `PairedOrder` two-body sum with the corrected one-body matrix 
produces a `PairedOrder` encoding equivalent to the `NormalOrder` encoding of the same 
molecular electronic Hamiltonian.

!!! info
    The returned one-body matrix is freshly allocated with a potentially promoted element 
    type (e.g., `Int` inputs promote to `Float64`, while float, rational, and complex 
    element types are preserved), whereas the returned two-body tensor is exactly 
    `last(inteData)`, not a copy.
"""
function formatMolecularInteData(::PairedOrder, inteData::MolInteTensor1B2B{T}, 
                                 nOrbital::Integer=size(first(inteData), 1); 
                                 hermiticity::Bool=true, 
                                 idxPairSymm::Bool=(hermiticity && T<:Real)) where 
                                {T<:SRealOrComplex}
    inte1B, inte2B = formatMolecularInteData(NormalOrder(), inteData, nOrbital; 
                                             idxPairSymm, hermiticity)
    eleT = (typeof∘inv∘one)(eltype(inte1B))
    newInte1B = similar(inte1B, eleT, size(inte1B))
    offset = nOrbital - 1
    prefactor = inv(2|>eleT)

    for j in 0:offset, i in 0:offset
        #> No correction contribution from cross-spin two-body integrals
        correction = neumaierSum(eleT, 0:offset) do k
            inte2B[begin+i, begin+k, begin+k, begin+j]
        end
        newInte1B[begin+i, begin+j] = inte1B[begin+i, begin+j] - prefactor * correction
    end

    (newInte1B, inte2B)
end

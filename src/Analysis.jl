export getFrustrationInfo

"""
    getFrustrationInfo(h::PauliSum, edgeThreshold::Real=0; inclusive::Bool=false) -> 
    Pair{Vector{PauliStr}, Vector{ NTuple{2, Int} }}

Compute the (anticommutation) frustration graph of the Pauli strings in `h`: each 
term (a weighted [`PauliStr`](@ref)) forms a vertex, and whether two vertices are joined by 
an edge is determined by the anticommutator of their corresponding Pauli strings (evaluated 
by [`checkAntiCom`](@ref)). The graph is returned not as a [`StrictGraph`](@ref) but as its 
structural information: 

    vertices => edges

where `vertices::Vector{PauliStr}` are copies of the Pauli strings stored inside `h` (i.e., 
no underlying data sharing) and `edges::Vector{NTuple{2, Int}}` lists the anticommuting 
pairs as one-based index pairs `(i, j)`, `i < j`, indexing into `vertices`. Such a graph 
records which terms in a target Hamiltonian fail to commute — e.g., as a basis for 
partitioning it into mutually commuting groups.

# Approximate frustration information
This method also supports returning an approximate frustration graph through the optional 
argument `edgeThreshold::Real`. Specifically, an edge `(i, j)` is included in `edges` only 
if the `i`-th and `j`-th `PauliStr` in `vertices` anticommute *and* the magnitude of their 
coefficient product exceeds `edgeThreshold` (or equals it when `inclusive=true`).

For a finite product, the comparison uses its stored real and imaginary components 
without rounding its magnitude. For anticommuting strings this magnitude is half the 
normalized Frobenius norm of the commutator of the two terms. With `inclusive=false`, 
the edge is present exactly when [`checkCommute`](@ref) returns `false` with 
`normTolerance=edgeThreshold`, provided the coefficient checks succeed. For non-finite 
products the comparison uses [`$(evalMagnitude|>repr)`](@ref).

A negative or NaN `edgeThreshold` raises an `ArgumentError`. If the coefficient product 
rounds to zero, the edge weight is also set to zero. In that case, the edge is 
included only when `edgeThreshold` is zero and `inclusive=true`. For coefficients with 
fixed-width signed integer components, any integer overflow while computing the coefficient 
product throws an `OverflowError`. To prune vertices by their own coefficient magnitude 
beforehand, apply [`curtail`](@ref) to `h` first.
"""
function getFrustrationInfo(h::PauliSum{T}, edgeThreshold::Real=0; inclusive::Bool=false
                            ) where {T<:SignedReal}
    edgeThreshold >= 0 || throw(ArgumentError("`edgeThreshold` must be non-negative."))

    validNodes = [PauliStr(str) for str in h.str]
    coeffs = h.coeff
    function keepEdge(i::Int, j::Int)
        product = adaptMul(coeffs[begin+i-1], coeffs[begin+j-1])
        if !isfinite(product)
            weight = evalMagnitude(product)
            return inclusive ? weight >= edgeThreshold : weight > edgeThreshold
        end
        order = compareCoeffNorm((product,), edgeThreshold)
        inclusive ? order >= 0 : order > 0
    end

    validNodes => collectFrustrationEdges(keepEdge, validNodes)
end


"""
    getFrustrationInfo(strings::AbstractVector{PauliStr}) -> 
    Pair{Vector{PauliStr}, Vector{ NTuple{2, Int} }}

Compute the (anticommutation) frustration graph of `strings`, treating each of its elements 
as a vertex. Two vertices are joined by an edge whenever their Pauli strings anticommute 
(via [`checkAntiCom`](@ref)). Same as `getFrustrationInfo(::PauliSum)`, this method returns 
the frustration graph by its underlying information as a `Pair`:

    strings => edges

where `edges::Vector{NTuple{2, Int}}` lists the anticommuting pairs as one-based index 
pairs `(i, j)`, `i < j`, indexing into `strings` in the given order.
"""
function getFrustrationInfo(strings::AbstractVector{PauliStr})
    strings => collectFrustrationEdges(Returns(true), strings)
end


"""
    collectFrustrationEdges(keepEdge::F, strings::AbstractVector{PauliStr}
                            ) where {F<:$AbstractCallable} ->
    Vector{NTuple{2, Int}}

Return the one-based index pairs `(i, j)` with `i < j` for which the corresponding Pauli
strings anticommute and `keepEdge(i, j)` returns `true`. Only anticommuting pairs are
passed to `keepEdge`.
"""
function collectFrustrationEdges(keepEdge::F, strings::AbstractVector{PauliStr}
                                 ) where {F<:AbstractCallable}
    nodeNum = length(strings)
    validEdges = NTuple{2, Int}[]

    for i in 1:(nodeNum-1), j in (i+1):nodeNum
        checkAntiCom(strings[begin+i-1], strings[begin+j-1]) || continue
        keepEdge(i, j) && push!(validEdges, (i, j))
    end

    validEdges
end

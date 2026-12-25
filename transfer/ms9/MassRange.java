package io.github.algorithms.mass;
import java.util.*;
import io.github.utils.*;
import io.github.io.DataManager;
import static io.github.utils.Parameters.*;
// MVMASS.buildIndex() populates timeseriesFFTs. Reuse upstream DFTUtils.MASS and expose all ranges.
public class MassRange extends MVMASS {
 public ArrayList<Long> probe(double[][] query,double threshold){
    var norms=DFTUtils.getQNorms(query);
    var sq=DFTUtils.getSumsOfSquares(query);
    ArrayList<Long> hits=new ArrayList<>();
    for(int f=0;f<N;f++){
        int n=DataManager.noSubsequences(f);
        var c=new CandidateSegment(f,0,n-1,null);
        int l=Integer.numberOfTrailingZeros(lib.nextPowerOfTwo(DataManager.getM(f))) - qLenLog2;
        var dist=DFTUtils.MASS(c,timeseriesFFTs[f][0],norms[0][l],sq,0);
        for(int u=0;u<n;u++)if(dist[u]<=threshold)hits.add(((long)f<<32)|u);
    }
    return hits;
 }
 public double memoryUsage(){
    long n=0;for(var t:timeseriesFFTs)n+=t[0].length;
    return 8e-6*n;
 }
}

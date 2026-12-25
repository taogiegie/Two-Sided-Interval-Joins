package io.github.algorithms.msindex;

import java.io.*;
import java.nio.*;
import java.nio.file.Path;
import java.util.*;
import java.util.logging.*;
import io.github.algorithms.AlgorithmType;
import io.github.io.DataManager;
import io.github.utils.lib;
import io.github.utils.rtreemulti.RTree;
import pl.edu.icm.jlargearrays.ConcurrencyUtils;
import static io.github.utils.Parameters.*;

/** Serial threshold adapter for MS-Index. Only seeds cross the process boundary. */
public class MS9 {
    static final int W=400, STRIDE=2001;
    static final DataInputStream in=new DataInputStream(new BufferedInputStream(System.in));
    static final DataOutputStream out=new DataOutputStream(new BufferedOutputStream(System.out));
    static double[][][] read(int n,int m) throws IOException {
        double[][][] x=new double[n][2][m];
        ByteBuffer b=ByteBuffer.allocate(m*8).order(ByteOrder.LITTLE_ENDIAN);
        for(double[][] row:x) for(double[] edge:row){
            in.readFully(b.array());
            b.asDoubleBuffer().get(edge);
        }
        return x;
    }
    static boolean constant(double[] x,int t){
        for(int i=t+1;i<t+W;i++) if(x[i]!=x[t]) return false;
        return true;
    }
    static void emit(DataOutputStream rows,int q,int t,long pair) throws IOException {
        rows.writeInt(q);
        rows.writeInt((int)(pair>>>32));
        rows.writeInt(t);
        rows.writeInt((int)pair);
    }

    static String edge(double[][][] x,double[][][] y,int e,DataOutputStream rows) throws Exception {
        long begin=System.nanoTime();
        N=x.length;
        qLen=W;
        maxM=x[0][e].length;
        nSubsequences=(long)N*(maxM-W+1);
        currQueryId=0;
        fftConfig(e);
        DataManager.data=new double[N][1][];
        for(int i=0;i<N;i++) DataManager.data[i][0]=lib.znorm(x[i][e]);
        RangeBench.fit(e);
        setDependentParametersPostLoad();
        DataManager.computeMeansStds();

        // lib.std uses a variance cutoff on the whole-series-normalized data.
        // Do not silently lose a varying source window at that cutoff.
        ArrayList<Long> suspect=new ArrayList<>();
        long zero=0;
        for(int f=0;f<N;f++) for(int u=0;u<=maxM-W;u++){
            double s=DataManager.getStd(f,0,u);
            if(!Double.isFinite(s)) throw new ArithmeticException("Non-finite source std");
            if(s==0){
                zero++;
                if(!constant(x[f][e],u)) suspect.add(((long)f<<32)|u);
            }
        }
        RTree.Builder.stalledSplits=0;
        MSIndex idx=null;
        if(zero<nSubsequences){
            idx=new MSIndex(true);
            idx.buildIndex();
        }
        long built=System.nanoTime();
        RangeBench.segs=RangeBench.points=RangeBench.checked=0;
        int before=rows.size();
        long nProbe=0,nConstant=0,nExtra=0,nRescaled=0;
        for(int q=0;q<y.length;q++) {
            double[] query=y[q][e];
            for(int t=STRIDE-1;t<=query.length-W;t+=STRIDE){
                nProbe++;
                if(constant(query,t)){ nConstant++; continue; }
                if(idx!=null){
                    // Guard the additive epsilon in lib.znorm on small query scales.
                    // Recenter and rescale only if the standard path is ill-conditioned.
                    double[] z=lib.znorm(Arrays.copyOfRange(query,t,t+W));
                    double norm=0;
                    for(double v:z) norm+=v*v;
                    List<Long> hits;
                    if(!Double.isFinite(norm)||Math.abs(norm-W)>W*1e-8){
                        nRescaled++;
                        double peak=0;
                        for(int j=0;j<W;j++){
                            z[j]=query[t+j]-query[t];
                            peak=Math.max(peak,Math.abs(z[j]));
                        }
                        for(int j=0;j<W;j++) z[j]/=peak;
                        hits=RangeBench.probe(idx,z,0);
                    } else hits=RangeBench.probe(idx,query,t);
                    for(long pair:hits) emit(rows,q,t,pair);
                }
                for(long pair:suspect) emit(rows,q,t,pair);
                nExtra+=suspect.size();
            }
        }
        long searched=System.nanoTime();
        return String.format(Locale.US,
            "{\"edge\":%d,\"build_s\":%.9f,\"search_s\":%.9f,\"coeffs\":%s,\"leaf\":%d,"+
            "\"source_positions\":%d,\"edge_probes\":%d,\"segments\":%d,\"positions\":%d,"+
            "\"passing\":%d,\"zero_std\":%d,\"fallback_windows\":%d,\"fallback_seeds\":%d,"+
            "\"constant_probes\":%d,\"rescaled_probes\":%d,\"split_guards\":%d}",
            e,(built-begin)*1e-9,(searched-built)*1e-9,Arrays.toString(fftCoefficients),indexLeafSize,
            nSubsequences,nProbe,RangeBench.segs,RangeBench.points,(rows.size()-before)/16,
            zero,suspect.size(),nExtra,nConstant,nRescaled,RTree.Builder.stalledSplits);
    }

    static void fftConfig(int edge){
        fftConfigPath="config"+edge;
        fftCoefficients=null;
        indexLeafSize=0;
        fftCoveredDistance=.40;
        setDependentParametersPreLoad();
    }
    static void request(int n) throws Exception {
        int m=in.readInt(), nx=in.readInt(), ny=in.readInt();
        var x=read(n,nx);
        var y=read(m,ny);
        ByteArrayOutputStream buf=new ByteArrayOutputStream();
        DataOutputStream rows=new DataOutputStream(buf);
        String a=edge(x,y,0,rows);
        String b=edge(x,y,1,rows);
        out.writeBytes("["+a+","+b+"]\n");
        buf.writeTo(out);
        out.flush();
    }
    public static void main(String[] args) throws Exception {
        // Upstream diagnostic println calls must not corrupt the binary channel.
        System.setOut(new PrintStream(OutputStream.nullOutputStream()));
        Logger.getGlobal().setLevel(Level.WARNING);
        algorithmType=AlgorithmType.MSINDEX;
        normalize=true;
        dataPath="a8";
        seed=1;
        indexing=parallel=false;
        channels=nQueryChannels=1;
        variatePaths.add(Path.of("e0"));
        DataManager.selectedVariatesSet=new HashSet<>(List.of(0));
        ConcurrencyUtils.setNumberOfThreads(1);
        RangeBench.tau=.95;
        out.writeBytes("MS9 "+System.getProperty("java.version")+"\n");
        out.flush();
        while(true){
            int n;
            try { n=in.readInt(); } catch (EOFException stop){ break; }
            request(n);
        }
        System.exit(0);
    }
}
